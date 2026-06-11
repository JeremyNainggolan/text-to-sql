#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SYNTHETIC SQL DATA GENERATOR - PHASE 1 (FAST GENERATION)
✅ Focus: High-speed generation using ICRL loop
✅ Skip: Heavy SQL Execution (Deferred to Phase 2)
✅ Output: Raw JSON with status="pending_validation"
✅ Fix: Explicit SQLite Prompting to reduce syntax errors
✅ Scoring: Hybrid K-Means range assignment (min+max per level, redirect overflow)
✅ Logging: Full detailed event log (generation, refinement, redirect, rejection)
"""

import signal
from contextlib import contextmanager
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import networkx as nx
import pandas as pd
import warnings
import datetime
import time
import sqlite3
import itertools
import random
import re
import glob
import json
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"


warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION
# ==============================================================================

MODEL_ID = "../../../models/Qwen3-32B"
JSON_PATH = "../../../dataset/train/train/train_tables.json"
TRAIN_DB_FOLDER = "../../../dataset/train/train/train_databases"
OUTPUT_FILE = "../../../outputs/offline-knowledge-construction/after-semhas/data-synthetic/data.json"
LOG_FILE = "../../../outputs/offline-knowledge-construction/after-semhas/data-synthetic/log.jsonl"

TARGET_TOTAL_DATA = 9428

# Difficulty Distribution
# Threshold berdasarkan hasil K-Means:
#   simple:      min=4,  max=17, centroid=11.94
#   moderate:    min=18, max=32, centroid=23.50
#   challenging: min=33, max=71, centroid=41.87
#
# Hybrid strategy:
#   - SQL dengan skor di luar range target TIDAK di-reject,
#     melainkan di-redirect ke level yang sesuai (jika bucket-nya belum penuh).
#   - SQL hanya di-reject jika skor < min level TERENDAH (< 4, terlalu trivial).
DIFFICULTY_CONFIG = {
    "simple":     {"quota_pct": 0.30, "min_score": 4,  "max_score": 17, "hint": "basic SELECT-WHERE"},
    "moderate":   {"quota_pct": 0.30, "min_score": 18, "max_score": 32, "hint": "JOIN + Aggregation"},
    "challenging": {"quota_pct": 0.40, "min_score": 33, "max_score": 71, "hint": "Subquery/CTE + HAVING"}
}

# Score → difficulty mapping (urutan dari tinggi ke rendah agar matching greedy)
SCORE_RANGES = [
    ("challenging", 33, 71),
    ("moderate",    18, 32),
    ("simple",       4, 17),
]

TARGET_COUNTS = {
    level: int(TARGET_TOTAL_DATA * cfg["quota_pct"])
    for level, cfg in DIFFICULTY_CONFIG.items()
}
# Adjust rounding error
TARGET_COUNTS["challenging"] = TARGET_TOTAL_DATA - \
    TARGET_COUNTS["simple"] - TARGET_COUNTS["moderate"]

# Hyperparameters for Speed
GENERATION_CONFIG = {
    "max_new_tokens": 512,        # Cukup untuk SQL, lebih cepat
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "do_sample": True,
    "repetition_penalty": 1.05,
}

STOP_STRINGS = ["\n\n", "Explanation:", "Note:",
                "This SQL", "```", "<think>", "</think>"]
MAX_INSTRUCTIONS = 100000
MAX_RETRY_PER_ITEM = 3          # Coba max 3x jika gagal generate/refine
GENERATION_TIMEOUT = 30         # Timeout per call
MAX_PROMPT_LENGTH = 8000       # Batas aman konteks

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

# ==============================================================================
# HELPER: SCORE → DIFFICULTY (Hybrid K-Means Range Assignment)
# ==============================================================================


def score_to_difficulty(score: int) -> str | None:
    """
    Memetakan skor kompleksitas ke level difficulty berdasarkan range K-Means.
    Return None jika skor di luar semua range (terlalu trivial atau ekstrem).
    """
    for level, lo, hi in SCORE_RANGES:
        if lo <= score <= hi:
            return level
    return None  # skor < 4 (trivial) atau > 71 (di luar range training)

# ==============================================================================
# EVENT LOGGER
# ==============================================================================


class EventLogger:
    """
    Mencatat setiap event penting ke file JSONL (1 event per baris).
    Format: newline-delimited JSON agar mudah di-stream dan di-parse ulang.
    """

    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        # Tulis header pemisah sesi baru
        self._write({
            "event": "SESSION_START",
            "timestamp": self._now(),
            "output_file": OUTPUT_FILE,
            "target_total": TARGET_TOTAL_DATA,
            "difficulty_config": {
                k: {"min": v["min_score"], "max": v["max_score"],
                    "quota_pct": v["quota_pct"]}
                for k, v in DIFFICULTY_CONFIG.items()
            }
        })

    @staticmethod
    def _now() -> str:
        return datetime.datetime.now().isoformat(timespec='milliseconds')

    def _write(self, record: dict):
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_generated(self, item_id: int, db_id: str, target_diff: str,
                      actual_diff: str, score: int, attempt: int,
                      sql: str, question: str, was_refined: bool):
        """Event: SQL berhasil di-generate dan diterima."""
        self._write({
            "event": "ACCEPTED",
            "timestamp": self._now(),
            "item_id": item_id,
            "db_id": db_id,
            "target_difficulty": target_diff,
            "actual_difficulty": actual_diff,
            "redirected": target_diff != actual_diff,
            "complexity_score": score,
            "attempt_number": attempt,
            "was_refined": was_refined,
            "question_preview": question[:120],
            "sql_preview": sql[:200],
        })

    def log_refinement(self, item_id: int, db_id: str, target_diff: str,
                       attempt: int, old_score: int, old_sql: str):
        """Event: Refinement dipicu karena skor terlalu rendah untuk target."""
        self._write({
            "event": "REFINEMENT_TRIGGERED",
            "timestamp": self._now(),
            "item_id": item_id,
            "db_id": db_id,
            "target_difficulty": target_diff,
            "attempt_number": attempt,
            "score_before_refine": old_score,
            "sql_before_refine": old_sql[:200],
            "reason": f"score {old_score} below min for '{target_diff}'",
        })

    def log_redirect(self, item_id: int, db_id: str, target_diff: str,
                     actual_diff: str, score: int, attempt: int, sql: str):
        """Event: SQL di-redirect ke level lain karena skor overflow/underflow range target."""
        self._write({
            "event": "REDIRECTED",
            "timestamp": self._now(),
            "item_id": item_id,
            "db_id": db_id,
            "target_difficulty": target_diff,
            "redirected_to": actual_diff,
            "complexity_score": score,
            "attempt_number": attempt,
            "sql_preview": sql[:200],
            "reason": f"score {score} outside range of '{target_diff}', fits '{actual_diff}'",
        })

    def log_rejected(self, item_id: int, db_id: str, target_diff: str,
                     reason: str, attempt: int, score: int = None,
                     sql: str = None, detail: str = ""):
        """Event: Item di-reject sepenuhnya (parse error, timeout, skor trivial, semua bucket penuh)."""
        self._write({
            "event": "REJECTED",
            "timestamp": self._now(),
            "item_id": item_id,
            "db_id": db_id,
            "target_difficulty": target_diff,
            "reject_reason": reason,
            "attempt_number": attempt,
            "complexity_score": score,
            "sql_preview": sql[:200] if sql else None,
            "detail": detail,
        })

    def log_session_end(self, collected: dict, stats: dict, elapsed_min: float):
        """Event: Sesi selesai, ringkasan statistik."""
        self._write({
            "event": "SESSION_END",
            "timestamp": self._now(),
            "elapsed_minutes": round(elapsed_min, 2),
            "collected": collected,
            "stats": stats,
        })

# ==============================================================================
# TIMEOUT CONTEXT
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
# SCHEMA GRAPH BUILDER
# ==============================================================================


class SchemaGraphBuilder:
    def __init__(self, json_path, train_databases_path):
        self.json_path = json_path
        self.train_databases_path = train_databases_path
        self.G = nx.DiGraph()
        self.semantic_map = {}

    def load_semantics(self):
        print("[INIT] Memuat Metadata Semantik...")
        csv_files = glob.glob(os.path.join(
            self.train_databases_path, "**", "*.csv"), recursive=True)
        count = 0
        for file in csv_files:
            try:
                df = pd.read_csv(file, encoding='latin1')
                table_name = os.path.basename(file).replace('.csv', '')
                for _, row in df.iterrows():
                    col_raw = row.get(
                        'original_column_name') or row.get('Field') or ''
                    desc_raw = row.get('column_description') or row.get(
                        'Description') or ''
                    col_name = str(col_raw).strip()
                    if col_name:
                        key = f"{table_name}.{col_name}".lower()
                        self.semantic_map[key] = str(desc_raw).strip()
                count += 1
            except Exception:
                pass
        print(f"[INIT] Semantik dimuat dari {count} file CSV.")

    def build_topology(self):
        print("[INIT] Membangun Graf Skema...")
        try:
            with open(self.json_path, 'r') as f:
                data = json.load(f)
        except FileNotFoundError:
            print(f"[ERROR] File tidak ditemukan: {self.json_path}")
            return None

        for db in data:
            db_id = db.get('db_id')
            tables = db.get('table_names_original', [])
            col_names = db.get('column_names_original', [])
            fks = db.get('foreign_keys', [])
            col_idx_map = {}

            for t_idx, table_name in enumerate(tables):
                t_node = f"{db_id}.{table_name}"
                self.G.add_node(t_node, type="table",
                                label=table_name, db_id=db_id)

            for c_idx, (t_idx, col_name) in enumerate(col_names):
                if t_idx == -1:
                    continue
                table_name = tables[t_idx]
                col_node = f"{db_id}.{table_name}.{col_name}"
                key = f"{table_name}.{col_name}".lower()
                desc = self.semantic_map.get(key, '')
                self.G.add_node(col_node, type="column",
                                label=col_name, description=desc)
                t_node = f"{db_id}.{table_name}"
                self.G.add_edge(t_node, col_node,
                                relation="type_2_containment")
                col_idx_map[c_idx] = (t_node, col_node)

            for (src_idx, tgt_idx) in fks:
                if src_idx in col_idx_map and tgt_idx in col_idx_map:
                    src_t, _ = col_idx_map[src_idx]
                    tgt_t, _ = col_idx_map[tgt_idx]
                    self.G.add_edge(src_t, tgt_t, relation="type_3_fk")
                    self.G.add_edge(tgt_t, src_t, relation="type_3_fk")

        print(
            f"[INIT] Graf selesai: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges.")
        return self.G

# ==============================================================================
# RANDOM WALK GENERATOR
# ==============================================================================


class RandomWalkGenerator:
    def __init__(self, graph):
        self.G = graph

    def generate_walk(self, db_id):
        tables = [n for n, a in self.G.nodes(
            data=True) if a['type'] == 'table' and n.startswith(f"{db_id}.")]
        if not tables:
            return []
        curr = random.choice(tables)
        path = [curr]
        target_depth = random.choice([2, 3, 4])  # Variasi kedalaman

        for _ in range(target_depth - 1):
            neis = [t for _, t, a in self.G.out_edges(
                curr, data=True) if a.get('relation') == 'type_3_fk']
            if not neis:
                break
            curr = random.choice(neis)
            if curr not in path:
                path.append(curr)
        return path

    def serialize_path_with_samples(self, path, db_id):
        db_path = os.path.join(TRAIN_DB_FOLDER, db_id, f"{db_id}.sqlite")
        has_db = os.path.exists(db_path)
        desc_list = []
        total_chars = 0

        for node in path:
            attrs = self.G.nodes[node]
            table_name = attrs.get('label', node.split('.')[-1])

            all_cols = []
            for _, c_node, rel in self.G.out_edges(node, data=True):
                if rel.get('relation') == 'type_2_containment':
                    c_attr = self.G.nodes[c_node]
                    desc = c_attr.get('description', '')
                    col_str = f"{c_attr['label']}"
                    if desc:
                        col_str += f" ({desc})"
                    all_cols.append(col_str)

            schema_str = f"Table '{table_name}' columns: [{', '.join(all_cols)}]"

            # Ambil 1 sample row saja untuk hemat token & waktu
            if has_db:
                try:
                    conn = sqlite3.connect(db_path)
                    cursor = conn.cursor()
                    # Gunakan backtick untuk keamanan nama tabel
                    cursor.execute(f"SELECT * FROM `{table_name}` LIMIT 1;")
                    rows = cursor.fetchall()
                    cols = [desc[0] for desc in cursor.description]
                    conn.close()
                    if rows:
                        sample_str = f"\n  Sample: {cols} → {list(rows[0])}"
                        schema_str += sample_str
                except Exception:
                    pass

            if total_chars + len(schema_str) + 500 > MAX_PROMPT_LENGTH:
                break

            desc_list.append(schema_str)
            total_chars += len(schema_str) + 2

        return "\n\n".join(desc_list)[:MAX_PROMPT_LENGTH]

# ==============================================================================
# REWARD VALIDATOR (Complexity Scoring)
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
        # Clean strings to avoid false positives
        sql_clean = re.sub(r'`[^`]*`', '', sql)
        sql_clean = re.sub(r"'[^']*'", '', sql_clean)
        sql_clean = re.sub(r'"[^"]*"', '', sql_clean)

        score = 0
        for kw, weight in RewardValidator.KEYWORD_WEIGHTS.items():
            if re.search(r'\b' + re.escape(kw) + r'\b', sql_clean):
                score += weight

        # Bonus subquery
        main_pos = sql_clean.find('SELECT')
        if main_pos != -1 and re.search(r'\bSELECT\b', sql_clean[main_pos + 6:]):
            score += 4
        return score

# ==============================================================================
# QWEN GENERATOR (Non-Thinking Mode + Strict SQLite Prompt)
# ==============================================================================


class QwenGenerator:
    def __init__(self, model_path):
        print(f"[AI] Memuat Model: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            dtype=torch.bfloat16,
            trust_remote_code=True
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
            text = text[start:end+1]

        try:
            return json.loads(text)
        except:
            return None

    def _generate(self, prompt: str) -> dict:
        messages = [
            {"role": "system", "content": "You are a SQLite Expert. Output JSON ONLY. DO NOT think step-by-step. Start directly with {."},
            {"role": "user", "content": prompt}
        ]

        text_input = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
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
                        stop_strings=STOP_STRINGS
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
        config = DIFFICULTY_CONFIG[target_difficulty]

        if target_difficulty == "simple":
            instr = "Basic SELECT/FROM/WHERE. Max 1 JOIN. No aggregation."
        elif target_difficulty == "moderate":
            instr = "Add GROUP BY or ORDER BY. Basic aggregation allowed."
        else:
            instr = "Use subquery/CTE + HAVING + CASE. Multiple JOINs."

        # ✅ PROMPT DIKHUSUSKAN UNTUK SQLITE
        prompt = f"""You are an expert SQLite developer. Your task is to generate a valid SQLite query.

[SCHEMA CONTEXT]
{context}

[TASK]
Generate a JSON object with keys: "question", "sql", "evidence".
Target Difficulty: {target_difficulty}.
Constraint: {instr}

[CRITICAL SQLITE RULES - MUST FOLLOW]
1. DIALECT STRICTNESS: Use ONLY standard SQLite syntax. 
   - FORBIDDEN: ILIKE (use LIKE), FULL OUTER JOIN (use LEFT JOIN), RIGHT JOIN (use LEFT JOIN), STRING_AGG (use GROUP_CONCAT), TOP (use LIMIT).
   - FORBIDDEN: MySQL style LIMIT (offset, count). Use only LIMIT count.
2. IDENTIFIER QUOTING: ALWAYS wrap table names and column names in backticks (`) if they contain spaces, hyphens, or special characters (e.g., `voice-actors`, `Product ID`). Even if unsure, using backticks is safe in SQLite.
3. NO HALLUCINATION: Use ONLY columns and tables explicitly listed in the [SCHEMA CONTEXT]. Do not invent columns.
4. OUTPUT FORMAT: Return ONLY raw JSON. No markdown, no explanations.

[EVIDENCE REQUIREMENT]
Explain abbreviations & value mappings clearly (e.g., "std refers to student").

[OUTPUT EXAMPLE]
{{"question": "...", "sql": "SELECT `col` FROM `table` WHERE ...", "evidence": "..."}}

Generate the JSON now:
"""

        result = self._generate(prompt)

        # Fallback evidence jika model lupa
        if result and 'sql' in result:
            if not result.get('evidence') or not result['evidence'].strip():
                result['evidence'] = self._auto_generate_evidence(
                    result['sql'], context)

        return result

    def generate_refinement(self, context: str, old_q: str, old_sql: str, target_difficulty: str) -> dict:
        """Meminta model memperbaiki kueri yang terlalu sederhana."""
        prompt = f"""[SCHEMA]
{context}
[TASK] The following SQL is too simple for '{target_difficulty}' level. Make it HARDER.
[OLD QUESTION] {old_q}
[OLD SQL] {old_sql}
[INSTRUCTION] Add complexity: Use Aggregation (GROUP BY), Complex Filters (HAVING/BETWEEN), or Subqueries.
[OUTPUT] JSON only: {{"question":"Refined...","sql":"SELECT...","evidence":"..."}}"""
        return self._generate(prompt)

    def _auto_generate_evidence(self, sql: str, context: str) -> str:
        evidences = []
        for table, col in re.findall(r'(\w+)\.(\w+)', sql):
            if len(col) <= 3 and col.islower():
                full = self._expand_abbreviation(col)
                if full != col:
                    evidences.append(f"{col}={full}")
        return "; ".join(evidences) if evidences else "Filter based on domain knowledge"

    def _expand_abbreviation(self, abbr: str) -> str:
        abbr_map = {'std': 'student', 'dept': 'department', 'prof': 'professor', 'crs': 'course',
                    'enr': 'enrollment', 'sem': 'semester', 'yr': 'year', 'id': 'identifier', 'num': 'number'}
        return abbr_map.get(abbr.lower(), abbr)

# ==============================================================================
# MAIN PIPELINE
# ==============================================================================


def main():
    print("=" * 70)
    print("🚀 PHASE 1: FAST DATA GENERATION (No Execution)")
    print("=" * 70)
    print(f"Target: {TARGET_TOTAL_DATA:,}")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Log:    {LOG_FILE}")
    print("=" * 70)

    # Init Components
    builder = SchemaGraphBuilder(JSON_PATH, TRAIN_DB_FOLDER)
    builder.load_semantics()
    graph = builder.build_topology()
    if not graph:
        return

    with open(JSON_PATH, 'r') as f:
        all_db_ids = [db['db_id'] for db in json.load(f)]

    walker = RandomWalkGenerator(graph)
    validator = RewardValidator()
    generator = QwenGenerator(MODEL_ID)
    logger = EventLogger(LOG_FILE)

    # Resume Logic
    dataset = []
    collected = {"simple": 0, "moderate": 0, "challenging": 0}

    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            for e in dataset:
                if e.get('difficulty') in collected:
                    collected[e['difficulty']] += 1
            print(f"[RESUME] Loaded {len(dataset):,} existing raw entries.")
        except Exception as e:
            print(f"[WARN] Resume failed: {e}")

    db_cycle = itertools.cycle(all_db_ids)
    stats = {
        "attempt_total": 0,
        "accepted": 0,
        "redirected": 0,
        "refined": 0,
        "parse_err": 0,
        "timeout": 0,
        "score_trivial": 0,   # skor < 4, semua level trivial
        "score_overflow": 0,  # skor > 71, di luar semua range
        "bucket_full_redirect": 0,  # redirect tapi bucket target juga penuh
    }

    start_time = time.time()
    last_log_time = time.time()
    LOG_INTERVAL = 5.0
    item_counter = len(dataset)  # global counter untuk log ID

    def select_target():
        avail = [l for l in DIFFICULTY_CONFIG if collected[l] < TARGET_COUNTS[l]]
        if not avail:
            return None
        return min(avail, key=lambda l: collected[l] / TARGET_COUNTS[l])

    print(f"\n📝 Starting generation loop...\n")

    while sum(collected.values()) < TARGET_TOTAL_DATA:
        target_diff = select_target()
        if target_diff is None:
            break

        current_db = next(db_cycle)
        item_counter += 1

        # 1. Generate Context (Random Walk)
        path = walker.generate_walk(current_db)
        if len(path) < 2:
            continue
        context = walker.serialize_path_with_samples(path, current_db)

        final_data = None
        accepted_diff = None
        was_refined = False
        last_score = None
        last_sql = None

        # 2. ICRL Loop (Generate → Score → Hybrid Assign → Refine if needed)
        for attempt in range(MAX_RETRY_PER_ITEM):
            stats["attempt_total"] += 1

            # --- Generate ---
            if attempt == 0:
                data = generator.generate_targeted(context, target_diff)
            else:
                if final_data and 'question' in final_data and 'sql' in final_data:
                    # Log sebelum refine dipanggil
                    logger.log_refinement(
                        item_id=item_counter, db_id=current_db,
                        target_diff=target_diff, attempt=attempt,
                        old_score=last_score, old_sql=last_sql or ""
                    )
                    data = generator.generate_refinement(
                        context, final_data['question'], final_data['sql'], target_diff
                    )
                    stats["refined"] += 1
                    was_refined = True
                else:
                    data = generator.generate_targeted(context, target_diff)

            # --- Parse check ---
            if not data or 'sql' not in data or not data.get('sql', '').strip():
                stats["parse_err"] += 1
                logger.log_rejected(
                    item_id=item_counter, db_id=current_db,
                    target_diff=target_diff, reason="parse_error",
                    attempt=attempt, detail="Model output tidak bisa di-parse ke JSON"
                )
                final_data = None
                continue

            sql = data['sql'].strip()
            score = validator.calculate_score(sql)
            last_score = score
            last_sql = sql

            # --- Hybrid assignment: score → level ---
            assigned_diff = score_to_difficulty(score)

            # Kasus 1: Skor trivial (< 4) atau overflow (> 71) — reject
            if assigned_diff is None:
                if score < 4:
                    stats["score_trivial"] += 1
                    logger.log_rejected(
                        item_id=item_counter, db_id=current_db,
                        target_diff=target_diff, reason="score_trivial",
                        attempt=attempt, score=score, sql=sql,
                        detail=f"score={score} < 4, terlalu trivial untuk semua level"
                    )
                else:
                    stats["score_overflow"] += 1
                    logger.log_rejected(
                        item_id=item_counter, db_id=current_db,
                        target_diff=target_diff, reason="score_overflow",
                        attempt=attempt, score=score, sql=sql,
                        detail=f"score={score} > 71, di luar range K-Means tertinggi"
                    )
                final_data = data
                continue

            # Kasus 2: Skor cocok dengan target level — langsung terima
            if assigned_diff == target_diff:
                final_data = data
                accepted_diff = target_diff
                break

            # Kasus 3: Skor tidak cocok target → coba redirect ke level yang sesuai
            # (Hybrid: tidak dibuang, tapi dialihkan jika bucket masih kosong)
            if collected[assigned_diff] < TARGET_COUNTS[assigned_diff]:
                logger.log_redirect(
                    item_id=item_counter, db_id=current_db,
                    target_diff=target_diff, actual_diff=assigned_diff,
                    score=score, attempt=attempt, sql=sql
                )
                stats["redirected"] += 1
                final_data = data
                accepted_diff = assigned_diff
                break
            else:
                # Bucket redirect juga penuh → perlu refine supaya skor masuk target
                stats["bucket_full_redirect"] += 1
                logger.log_rejected(
                    item_id=item_counter, db_id=current_db,
                    target_diff=target_diff, reason="redirect_bucket_full",
                    attempt=attempt, score=score, sql=sql,
                    detail=(f"score={score} → harusnya '{assigned_diff}' "
                            f"tapi bucket penuh ({collected[assigned_diff]}/{TARGET_COUNTS[assigned_diff]}), "
                            f"akan coba refine ke '{target_diff}'")
                )
                final_data = data  # simpan untuk refinement berikutnya
                continue

        # --- Cek apakah ada data yang diterima ---
        if final_data is None or accepted_diff is None:
            logger.log_rejected(
                item_id=item_counter, db_id=current_db,
                target_diff=target_diff, reason="max_retry_exhausted",
                attempt=MAX_RETRY_PER_ITEM,
                score=last_score, sql=last_sql,
                detail=f"Semua {MAX_RETRY_PER_ITEM} attempt habis tanpa hasil valid"
            )
            continue

        # 3. Catat accepted item
        stats["accepted"] += 1
        logger.log_generated(
            item_id=item_counter, db_id=current_db,
            target_diff=target_diff, actual_diff=accepted_diff,
            score=last_score, attempt=attempt + 1,
            sql=final_data['sql'], question=final_data.get('question', ''),
            was_refined=was_refined
        )

        # 4. Save Entry ke dataset
        entry = {
            "question_id": len(dataset) + 1,
            "db_id": current_db,
            "question": final_data.get('question', ''),
            "sql": final_data['sql'],
            "evidence": final_data.get('evidence', 'Auto-generated'),
            "complexity_score": last_score,
            "difficulty": accepted_diff,
            "target_difficulty": target_diff,           # difficulty yang semula ditargetkan
            "was_redirected": target_diff != accepted_diff,
            "was_refined": was_refined,
            "status": "pending_validation",
            "metadata": {
                "tables": [n.split('.')[-1] for n in path],
                "gen_attempts": attempt + 1,
                "gen_timestamp": datetime.datetime.now().isoformat(timespec='milliseconds'),
            }
        }
        dataset.append(entry)
        collected[accepted_diff] += 1

        # Periodic Save setiap 50 item
        if len(dataset) % 50 == 0:
            with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                json.dump(dataset, f, indent=2, ensure_ascii=False)

        # Progress Logging (throttled)
        now = time.time()
        if now - last_log_time >= LOG_INTERVAL:
            total = sum(collected.values())
            elapsed = now - start_time
            rate = total / elapsed if elapsed > 0 else 0
            eta_sec = (TARGET_TOTAL_DATA - total) / rate if rate > 0 else 0
            h, rem = divmod(int(eta_sec), 3600)
            m, s = divmod(rem, 60)
            print(
                f"\rProgress: {total}/{TARGET_TOTAL_DATA} | Rate: {rate:.2f} it/s | ETA: {h}h {m}m | "
                f"S:{collected['simple']} M:{collected['moderate']} C:{collected['challenging']} | "
                f"Redirect:{stats['redirected']} Refined:{stats['refined']} Err:{stats['parse_err']}",
                end='', flush=True
            )
            last_log_time = now

    # Final Save
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    total_time = (time.time() - start_time) / 60
    logger.log_session_end(collected=collected,
                           stats=stats, elapsed_min=total_time)

    print("\n\n" + "=" * 70)
    print("✅ PHASE 1 COMPLETE")
    print(f"⏱  Total Time       : {total_time:.1f} minutes")
    print(f"💾 Saved Raw Data   : {OUTPUT_FILE}")
    print(f"📋 Event Log        : {LOG_FILE}")
    print(
        f"📊 Collected        : Simple={collected['simple']} | Moderate={collected['moderate']} | Challenging={collected['challenging']}")
    print(f"📊 Attempts         : {stats['attempt_total']}")
    print(f"   ├─ Accepted      : {stats['accepted']}")
    print(f"   ├─ Redirected    : {stats['redirected']}")
    print(f"   ├─ Refined       : {stats['refined']}")
    print(f"   ├─ Parse Error   : {stats['parse_err']}")
    print(f"   ├─ Score Trivial : {stats['score_trivial']} (skor < 4)")
    print(f"   ├─ Score Overflow: {stats['score_overflow']} (skor > 71)")
    print(
        f"   └─ Bucket Full   : {stats['bucket_full_redirect']} (redirect tapi bucket penuh)")
    print("\n⚠️  NEXT STEP: Run 'data_syn_validate.py' to filter invalid SQLs.")
    print("=" * 70)


if __name__ == "__main__":
    main()
