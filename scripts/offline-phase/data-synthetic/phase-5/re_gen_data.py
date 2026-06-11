#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PHASE 4: REGENERATE FAILED DATA
✅ Input  : phase_4_invalid.json (data dengan status invalid_quality / execution_failed / judge_failed)
✅ Process: Ambil db_id, metadata, actual_difficulty → generate question-sql pair baru via LLM
✅ Output : phase_4_regenerated.json
✅ Model  : Aligned sepenuhnya dengan gen_data.py (config, tokenizer, generate, cleaning)
"""

import signal
from contextlib import contextmanager
import time
import datetime
import re
import json
import os
import torch
import warnings
from transformers import AutoModelForCausalLM, AutoTokenizer
import sqlite3

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION — sesuaikan path sebelum dijalankan
# ==============================================================================

MODEL_ID = "../../../models/Qwen3-32B"
TRAIN_DB_FOLDER = "../../../dataset/train/train/train_databases"
INPUT_FILE = "phase_4_invalid.json"
OUTPUT_FILE = "phase_4_regenerated.json"
LOG_FILE = "phase_4_regen_log.jsonl"

# Aligned dengan gen_data.py
GENERATION_CONFIG = {
    "max_new_tokens":     512,
    "temperature":        0.7,
    "top_p":              0.8,
    "top_k":              20,
    "do_sample":          True,
    "repetition_penalty": 1.05,
}

STOP_STRINGS = ["\n\n", "Explanation:", "Note:",
                "This SQL", "```", "<think>", "</think>"]

DIFFICULTY_CONFIG = {
    "simple":      {"min_score": 4,  "max_score": 17, "hint": "basic SELECT-WHERE"},
    "moderate":    {"min_score": 18, "max_score": 32, "hint": "JOIN + Aggregation"},
    "challenging": {"min_score": 33, "max_score": 71, "hint": "Subquery/CTE + HAVING"},
}

SCORE_RANGES = [
    ("challenging", 33, 71),
    ("moderate",    18, 32),
    ("simple",       4, 17),
]

MAX_RETRY_PER_ITEM = 3
GENERATION_TIMEOUT = 30
MAX_PROMPT_LENGTH = 8000

os.makedirs(os.path.dirname(OUTPUT_FILE) or ".", exist_ok=True)

# ==============================================================================
# TIMEOUT CONTEXT (identik dengan gen_data.py)
# ==============================================================================


class TimeoutError(Exception):
    pass


def timeout_handler(signum, frame):
    raise TimeoutError()


@contextmanager
def timeout_context(seconds):
    if os.name != 'posix':
        yield
        return
    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)

# ==============================================================================
# REWARD VALIDATOR (identik dengan gen_data.py)
# ==============================================================================


class RewardValidator:
    KEYWORD_WEIGHTS = {
        'SELECT': 1, 'FROM': 1, 'LIMIT': 1, 'AS': 1, 'AND': 1, 'OR': 1, 'NOT': 1, 'ASC': 1, 'DESC': 1,
        'WHERE': 2, 'ORDER BY': 2, 'JOIN': 2, 'ON': 2, 'DISTINCT': 2, 'IN': 2, 'BETWEEN': 2, 'LIKE': 2,
        'GROUP BY': 3, 'HAVING': 3, 'CASE': 3, 'COUNT': 3, 'SUM': 3, 'AVG': 3, 'MAX': 3, 'MIN': 3,
        'EXCEPT': 4, 'INTERSECT': 4, 'UNION': 4, 'WITH': 4, 'EXISTS': 4,
    }

    @staticmethod
    def calculate_score(sql_query: str) -> int:
        if not sql_query:
            return 0
        sql = sql_query.upper()
        sql_clean = re.sub(r'`[^`]*`', '', sql)
        sql_clean = re.sub(r"'[^']*'", '', sql_clean)
        sql_clean = re.sub(r'"[^"]*"', '', sql_clean)
        score = 0
        for kw, weight in RewardValidator.KEYWORD_WEIGHTS.items():
            if re.search(r'\b' + re.escape(kw) + r'\b', sql_clean):
                score += weight
        main_pos = sql_clean.find('SELECT')
        if main_pos != -1 and re.search(r'\bSELECT\b', sql_clean[main_pos + 6:]):
            score += 4
        return score


def score_to_difficulty(score: int) -> str | None:
    for level, lo, hi in SCORE_RANGES:
        if lo <= score <= hi:
            return level
    return None

# ==============================================================================
# SCHEMA FETCHER — ambil schema tabel dari SQLite langsung
# ==============================================================================


def fetch_schema_context(db_id: str, tables: list) -> str:
    """
    Ambil schema + 1 sample row untuk setiap tabel dalam metadata.tables.
    Output: string context untuk prompt (format sama dengan gen_data.py).
    """
    db_path = os.path.join(TRAIN_DB_FOLDER, db_id, f"{db_id}.sqlite")
    if not os.path.exists(db_path):
        return f"[ERROR] Database file not found: {db_path}"

    desc_list = []
    total_chars = 0

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        for table_name in tables:
            try:
                # Ambil info kolom
                cursor.execute(f"PRAGMA table_info(`{table_name}`)")
                cols_info = cursor.fetchall()
                col_names = [row[1] for row in cols_info]

                schema_str = f"Table '{table_name}' columns: [{', '.join(col_names)}]"

                # Ambil 1 sample row
                cursor.execute(f"SELECT * FROM `{table_name}` LIMIT 1")
                rows = cursor.fetchall()
                if rows:
                    schema_str += f"\n  Sample: {col_names} → {list(rows[0])}"

                if total_chars + len(schema_str) + 500 > MAX_PROMPT_LENGTH:
                    break

                desc_list.append(schema_str)
                total_chars += len(schema_str) + 2

            except Exception as e:
                desc_list.append(
                    f"Table '{table_name}' [Error reading schema: {e}]")

        conn.close()

    except Exception as e:
        return f"[ERROR] Cannot connect to DB {db_id}: {e}"

    return "\n\n".join(desc_list)[:MAX_PROMPT_LENGTH]

# ==============================================================================
# QWEN GENERATOR (identik dengan gen_data.py)
# ==============================================================================


class QwenGenerator:
    def __init__(self, model_path: str):
        print(f"[AI] Memuat Model: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        self.model.eval()
        print(
            f"[AI] Model siap | Device: {next(self.model.parameters()).device}")

    def _clean_output_to_json(self, text: str) -> dict:
        if not text:
            return None
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
        if '<think>' in text:
            start_json = text.find('{')
            if start_json != -1:
                text = text[start_json:]
        text = re.sub(r'```(?:json)?\s*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'```', '', text)
        start = text.find('{')
        end = text.rfind('}')
        if start != -1 and end != -1 and end > start:
            text = text[start:end + 1]
        try:
            return json.loads(text)
        except Exception:
            return None

    def _generate(self, prompt: str) -> dict:
        messages = [
            {"role": "system", "content": "You are a SQLite Expert. Output JSON ONLY. DO NOT think step-by-step. Start directly with {."},
            {"role": "user",   "content": prompt},
        ]
        text_input = self.tokenizer.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(
            [text_input], return_tensors="pt").to(self.model.device)
        generate_kwargs = {k: v for k,
                           v in GENERATION_CONFIG.items() if v is not None}
        if self.tokenizer.pad_token_id:
            generate_kwargs["pad_token_id"] = self.tokenizer.pad_token_id
        if self.tokenizer.eos_token_id:
            generate_kwargs["eos_token_id"] = self.tokenizer.eos_token_id

        try:
            with timeout_context(GENERATION_TIMEOUT):
                with torch.no_grad():
                    outputs = self.model.generate(
                        **inputs, **generate_kwargs,
                        tokenizer=self.tokenizer,
                        stop_strings=STOP_STRINGS,
                    )
        except TimeoutError:
            return None
        except Exception:
            return None

        generated_ids = [out[len(inp):]
                         for inp, out in zip(inputs.input_ids, outputs)]
        response = self.tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True)[0]
        return self._clean_output_to_json(response)

    def generate_targeted(self, context: str, target_difficulty: str) -> dict:
        if target_difficulty == "simple":
            instr = "Basic SELECT/FROM/WHERE. Max 1 JOIN. No aggregation."
        elif target_difficulty == "moderate":
            instr = "Add GROUP BY or ORDER BY. Basic aggregation allowed."
        else:
            instr = "Use subquery/CTE + HAVING + CASE. Multiple JOINs."

        prompt = f"""You are an expert SQLite developer. Your task is to generate a valid SQLite query.

[SCHEMA CONTEXT]
{context}

[TASK]
Generate a JSON object with keys: "question", "sql", "evidence".
Target Difficulty: {target_difficulty}.
Constraint: {instr}

[CRITICAL SQLITE RULES - MUST FOLLOW]
1. DIALECT STRICTNESS: Use ONLY standard SQLite syntax.
   - FORBIDDEN: ILIKE, FULL OUTER JOIN, RIGHT JOIN, STRING_AGG, TOP.
   - FORBIDDEN: MySQL style LIMIT (offset, count). Use only LIMIT count.
2. IDENTIFIER QUOTING: ALWAYS wrap table/column names in backticks (`).
3. NO HALLUCINATION: Use ONLY columns and tables listed in [SCHEMA CONTEXT].
4. OUTPUT FORMAT: Return ONLY raw JSON. No markdown, no explanations.

[EVIDENCE REQUIREMENT]
Explain abbreviations & value mappings clearly (e.g., "std refers to student").

[OUTPUT EXAMPLE]
{{"question": "...", "sql": "SELECT `col` FROM `table` WHERE ...", "evidence": "..."}}

Generate the JSON now:
"""
        result = self._generate(prompt)
        if result and 'sql' in result:
            if not result.get('evidence') or not result['evidence'].strip():
                result['evidence'] = "Filter based on domain knowledge"
        return result

# ==============================================================================
# SIMPLE LOGGER
# ==============================================================================


class RegenLogger:
    def __init__(self, log_path: str):
        self.log_path = log_path
        self._write({
            "event":      "REGEN_SESSION_START",
            "timestamp":  self._now(),
            "input_file": INPUT_FILE,
            "output_file": OUTPUT_FILE,
            "model":      MODEL_ID,
        })

    @staticmethod
    def _now() -> str:
        return datetime.datetime.now().isoformat(timespec='milliseconds')

    def _write(self, record: dict):
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_accepted(self, question_id, db_id, difficulty, score, attempts):
        self._write({"event": "ACCEPTED", "timestamp": self._now(),
                     "question_id": question_id, "db_id": db_id,
                     "difficulty": difficulty, "score": score, "attempts": attempts})

    def log_rejected(self, question_id, db_id, reason):
        self._write({"event": "REJECTED", "timestamp": self._now(),
                     "question_id": question_id, "db_id": db_id, "reason": reason})

    def log_session_end(self, total, accepted, rejected, elapsed_min):
        self._write({"event": "REGEN_SESSION_END", "timestamp": self._now(),
                     "total_input": total, "accepted": accepted,
                     "rejected": rejected, "elapsed_minutes": round(elapsed_min, 2)})

# ==============================================================================
# MAIN PIPELINE
# ==============================================================================


def main():
    print("=" * 70)
    print("🔄 PHASE 4: REGENERATE FAILED DATA")
    print("=" * 70)
    print(f"Input : {INPUT_FILE}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Log   : {LOG_FILE}")
    print("=" * 70)

    # Load invalid items
    with open(INPUT_FILE, 'r', encoding='utf-8') as f:
        invalid_items = json.load(f)
    print(f"\n📂 Loaded {len(invalid_items)} invalid items")

    # Load existing output untuk resume
    regenerated = []
    processed_ids = set()
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                regenerated = json.load(f)
            processed_ids = {item["source_question_id"]
                             for item in regenerated}
            print(f"[RESUME] {len(regenerated)} item sudah ada, dilanjutkan.")
        except Exception as e:
            print(f"[WARN] Resume gagal: {e}")

    validator = RewardValidator()
    generator = QwenGenerator(MODEL_ID)
    logger = RegenLogger(LOG_FILE)

    stats = {"accepted": 0, "rejected": 0, "parse_err": 0, "score_mismatch": 0}
    start_time = time.time()
    new_question_id = len(regenerated) + 1

    print(f"\n{'='*70}")
    print("🔁 Mulai Regenerasi...")
    print(f"{'='*70}\n")

    for idx, old_item in enumerate(invalid_items, 1):
        source_id = old_item.get("question_id", idx)

        # Skip jika sudah diproses (resume)
        if source_id in processed_ids:
            continue

        db_id = old_item["db_id"]
        tables = old_item.get("metadata", {}).get("tables", [])
        # actual difficulty dari data lama
        difficulty = old_item.get("difficulty", "moderate")

        print(f"[{idx}/{len(invalid_items)}] Regenerating Q#{source_id} | DB: {db_id} | Difficulty: {difficulty}")

        # Ambil schema context dari tabel yang sama (metadata.tables)
        context = fetch_schema_context(db_id, tables)
        if context.startswith("[ERROR]"):
            print(f"  ⚠️  Schema error: {context}")
            stats["rejected"] += 1
            logger.log_rejected(source_id, db_id, f"schema_error: {context}")
            continue

        # Generate dengan retry
        accepted_data = None
        accepted_score = None
        success = False

        for attempt in range(1, MAX_RETRY_PER_ITEM + 1):
            data = generator.generate_targeted(context, difficulty)

            if not data or 'sql' not in data or not data.get('sql', '').strip():
                stats["parse_err"] += 1
                print(f"  Attempt {attempt}: parse error")
                continue

            sql = data['sql'].strip()
            score = validator.calculate_score(sql)
            assigned_diff = score_to_difficulty(score)

            # Terima jika skor cocok dengan difficulty target
            # (atau difficulty apapun jika semua attempt gagal match)
            if assigned_diff == difficulty or attempt == MAX_RETRY_PER_ITEM:
                accepted_data = data
                accepted_score = score
                success = True
                print(
                    f"  Attempt {attempt}: ✅ accepted | score={score} | diff={assigned_diff or 'out-of-range'}")
                break
            else:
                print(
                    f"  Attempt {attempt}: score={score} → {assigned_diff}, target={difficulty}, retry...")

        if not success or accepted_data is None:
            stats["rejected"] += 1
            logger.log_rejected(source_id, db_id, "max_retry_exhausted")
            continue

        # Bangun entry baru — format identik dengan gen_data.py
        new_entry = {
            "question_id":       new_question_id,
            "db_id":             db_id,
            "question":          accepted_data.get("question", ""),
            "sql":               accepted_data["sql"],
            "evidence":          accepted_data.get("evidence", "Auto-generated"),
            "complexity_score":  accepted_score,
            "difficulty":        score_to_difficulty(accepted_score) or difficulty,
            "target_difficulty": difficulty,   # actual difficulty dari data lama = target baru
            "was_redirected":    False,
            "was_refined":       False,
            "status":            "pending_validation",
            "metadata": {
                "tables":          tables,                  # diambil dari metadata lama
                "gen_attempts":    MAX_RETRY_PER_ITEM,
                "gen_timestamp":   datetime.datetime.now().isoformat(timespec='milliseconds'),
            },
            # Referensi ke data lama untuk traceability
            "source_question_id": source_id,
        }

        regenerated.append(new_entry)
        processed_ids.add(source_id)
        stats["accepted"] += 1
        new_question_id += 1

        logger.log_accepted(source_id, db_id, difficulty,
                            accepted_score, attempt)

        # Periodic save setiap 50 item
        if len(regenerated) % 50 == 0:
            with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                json.dump(regenerated, f, indent=2, ensure_ascii=False)
            print(f"  💾 Progress saved ({len(regenerated)} items)")

    # Final save
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(regenerated, f, indent=2, ensure_ascii=False)

    total_time = (time.time() - start_time) / 60
    logger.log_session_end(
        total=len(invalid_items),
        accepted=stats["accepted"],
        rejected=stats["rejected"],
        elapsed_min=total_time,
    )

    print("\n\n" + "=" * 70)
    print("✅ PHASE 4 REGENERATION COMPLETE")
    print("=" * 70)
    print(f"⏱  Total Time     : {total_time:.2f} minutes")
    print(f"💾 Output         : {OUTPUT_FILE}")
    print(f"📋 Log            : {LOG_FILE}")
    print(f"\n📊 RESULTS:")
    print(f"   Total Input    : {len(invalid_items)}")
    print(f"   ├─ Accepted    : {stats['accepted']}")
    print(f"   ├─ Rejected    : {stats['rejected']}")
    print(f"   └─ Parse Error : {stats['parse_err']}")
    print("\n⚠️  NEXT STEP: Jalankan check_quality.py untuk validasi data baru.")
    print("=" * 70)


if __name__ == "__main__":
    main()
