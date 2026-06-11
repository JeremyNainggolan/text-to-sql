#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SYNTHETIC SQL DATA GENERATOR - PHASE 1 (FAST GENERATION)
✅ Focus: High-speed generation using ICRL loop
✅ Skip: Heavy SQL Execution (Deferred to Phase 2)
✅ Output: Raw JSON with status="pending_validation"
✅ Fix: Explicit SQLite Prompting to reduce syntax errors
✅ Scoring: Component-based (c1/c2/co) from Spider eval_hardness via sqlglot
           Labels: easy | medium | hard | extra  (Spider convention)
✅ ICRL Feedback: Per-component feedback — refinement tells model WHICH
                  component is missing, not just "add complexity"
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
import sqlglot
import sqlglot.expressions as exp

os.environ["CUDA_VISIBLE_DEVICES"] = "1"

warnings.filterwarnings("ignore")

# ==============================================================================
# CONFIGURATION
# ==============================================================================

MODEL_ID = "../../../models/Qwen3-32B"
JSON_PATH = "../../../dataset/train/train/train_tables.json"
TRAIN_DB_FOLDER = "../../../dataset/train/train/train_databases"
OUTPUT_FILE = "../../../outputs/offline-knowledge-construction/after-semhas/data-synthetic/phase_1_data.json"
LOG_FILE = "../../../outputs/offline-knowledge-construction/after-semhas/data-synthetic/log.jsonl"

TARGET_TOTAL_DATA = 9428

# ---------------------------------------------------------------------------
# Difficulty config — Spider eval_hardness labels
#
# Label mapping dari (c1, c2, co) mengikuti Spider evaluation.py persis.
# Distribusi quota mencerminkan distribusi empiris BIRD dev set
# setelah relabeling: easy≈18%, medium≈38%, hard≈27%, extra≈17%
# Sesuaikan quota_pct jika distribusi target anda berbeda.
#
# "target_components" digunakan sebagai panduan prompt ke model:
#   c1 = count_component1 (WHERE/GROUP/ORDER/LIMIT/JOIN/OR/LIKE)
#   c2 = count_component2 (nested SQL: IUEN + subquery di WHERE)
#   co = count_others      (multi-agg, multi-select col, multi-WHERE cond,
#                           multi-GROUP col)
# ---------------------------------------------------------------------------
DIFFICULTY_CONFIG = {
    "easy": {
        "quota_pct": 0.25,
        # Kondisi: c1 <= 1 AND co == 0 AND c2 == 0
        "target_components": {"c1_max": 1, "c2": 0, "co": 0},
        "hint": (
            "Simple SELECT. At most 1 clause from: WHERE / ORDER BY / LIMIT / 1 JOIN. "
            "No aggregation, no subquery, no set operation. Single column in SELECT."
        ),
    },
    "medium": {
        "quota_pct": 0.25,
        # Kondisi: (co<=2 AND c1<=1 AND c2==0) OR (c1<=2 AND co<2 AND c2==0)
        "target_components": {"c1_range": (1, 2), "c2": 0, "co_max": 1},
        "hint": (
            "Moderate complexity. Use GROUP BY or JOIN (c1=1..2). "
            "Add 1 aggregate (COUNT/SUM/AVG) — but only one. No subquery or UNION/INTERSECT/EXCEPT. "
            "Multiple SELECT columns allowed."
        ),
    },
    "hard": {
        "quota_pct": 0.25,
        # Kondisi: (co>2 AND c1<=2 AND c2==0) OR (2<c1<=3 AND co<=2 AND c2==0)
        #           OR (c1<=1 AND co==0 AND c2<=1)
        "target_components": {"c1_range": (2, 3), "c2_max": 1, "co_max": 2},
        "hint": (
            "Hard query. Choose ONE path: "
            "(A) Dense clauses: c1=2..3 (e.g. JOIN + GROUP BY + HAVING or ORDER BY) with ≤2 aggregates, no subquery. "
            "(B) Subquery path: 1 subquery in WHERE (IN/EXISTS), minimal other clauses (c1<=1, co=0). "
            "Do NOT use UNION/INTERSECT/EXCEPT."
        ),
    },
    "extra": {
        "quota_pct": 0.25,
        # Kondisi: semua kasus yang jatuh di luar easy/medium/hard
        # Secara praktis: c2>=1 dengan c1 atau co yang besar, atau c2>=2
        "target_components": {"c2_min": 1, "c1_or_co_elevated": True},
        "hint": (
            "Extra hard. Use at least 1 subquery in WHERE PLUS complex outer query "
            "(JOIN + GROUP BY, or multiple aggregates), OR use UNION/INTERSECT/EXCEPT with non-trivial sub-selects. "
            "CTE (WITH) encouraged for readability."
        ),
    },
}

# Urutan untuk matching greedy (dari paling complex ke paling simple)
DIFFICULTY_ORDER = ["extra", "hard", "medium", "easy"]

TARGET_COUNTS = {
    level: int(TARGET_TOTAL_DATA * cfg["quota_pct"])
    for level, cfg in DIFFICULTY_CONFIG.items()
}
# Adjust rounding error ke level 'extra' (sisa pembulatan)
TARGET_COUNTS["extra"] = (
    TARGET_TOTAL_DATA
    - TARGET_COUNTS["easy"]
    - TARGET_COUNTS["medium"]
    - TARGET_COUNTS["hard"]
)

# Hyperparameters for Speed
GENERATION_CONFIG = {
    "max_new_tokens": 512,
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "do_sample": True,
    "repetition_penalty": 1.05,
}

STOP_STRINGS = ["\n\n", "Explanation:", "Note:",
                "This SQL", "```", "<think>", "</think>"]
MAX_INSTRUCTIONS = 100000
MAX_RETRY_PER_ITEM = 3
GENERATION_TIMEOUT = 30
MAX_PROMPT_LENGTH = 8000

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)


# ==============================================================================
# COMPONENT-BASED SCORING  (replika Spider eval_hardness via sqlglot)
# ==============================================================================

def _get_nested_sql(tree) -> list:
    """
    Temukan semua nested SQL:
      - Set operations: INTERSECT / UNION / EXCEPT
      - Subquery di dalam klausa WHERE
    Konsisten dengan get_nestedSQL() di Spider evaluation.py.
    """
    nested = []
    for node in tree.find_all((exp.Intersect, exp.Union, exp.Except)):
        nested.append(node)
    where = tree.find(exp.Where)
    if where:
        for subq in where.find_all(exp.Subquery):
            nested.append(subq)
    return nested


def count_component1(tree) -> int:
    """
    +1 jika ada WHERE
    +1 jika ada GROUP BY (non-empty)
    +1 jika ada ORDER BY
    +1 jika ada LIMIT
    +n untuk setiap JOIN di level terluar (bukan dalam subquery)
    +1 untuk setiap OR di WHERE / HAVING
    +1 untuk setiap LIKE di WHERE / HAVING
    """
    count = 0
    where  = tree.find(exp.Where)
    group  = tree.find(exp.Group)
    order  = tree.find(exp.Order)
    limit  = tree.find(exp.Limit)
    having = tree.find(exp.Having)

    if where:  count += 1
    if group and group.expressions: count += 1
    if order:  count += 1
    if limit:  count += 1

    for join in tree.find_all(exp.Join):
        if join.find_ancestor(exp.Subquery) is None:
            count += 1

    for clause in [where, having]:
        if clause:
            count += len(list(clause.find_all(exp.Or)))
            count += len(list(clause.find_all(exp.Like)))

    return count


def count_component2(tree) -> int:
    """Jumlah nested SQL (IUEN + subquery di WHERE)."""
    return len(_get_nested_sql(tree))


def count_others(tree) -> int:
    """
    +1 jika total fungsi agregat > 1
    +1 jika jumlah kolom SELECT > 1
    +1 jika jumlah kondisi WHERE > 1  (leaf node dari AND/OR chain)
    +1 jika jumlah kolom GROUP BY > 1
    """
    count = 0
    select_node = tree.find(exp.Select)
    where  = tree.find(exp.Where)
    group  = tree.find(exp.Group)
    order  = tree.find(exp.Order)
    having = tree.find(exp.Having)

    agg_count = 0
    for clause in [select_node, where, group, order, having]:
        if clause:
            agg_count += len(list(clause.find_all(exp.AggFunc)))
    if agg_count > 1:
        count += 1

    if select_node and len(select_node.expressions) > 1:
        count += 1

    if where:
        def count_leaf_conds(node):
            if isinstance(node, (exp.And, exp.Or)):
                return count_leaf_conds(node.left) + count_leaf_conds(node.right)
            return 1
        if count_leaf_conds(where.this) > 1:
            count += 1

    if group and len(group.expressions) > 1:
        count += 1

    return count


def eval_hardness(tree) -> tuple[str, int, int, int]:
    """
    Replikasi persis Evaluator.eval_hardness() dari Spider evaluation.py.
    Return: (label, c1, c2, co)
    label: 'easy' | 'medium' | 'hard' | 'extra'
    """
    c1 = count_component1(tree)
    c2 = count_component2(tree)
    co = count_others(tree)

    if c1 <= 1 and co == 0 and c2 == 0:
        label = 'easy'
    elif (co <= 2 and c1 <= 1 and c2 == 0) or \
         (c1 <= 2 and co < 2 and c2 == 0):
        label = 'medium'
    elif (co > 2 and c1 <= 2 and c2 == 0) or \
         (2 < c1 <= 3 and co <= 2 and c2 == 0) or \
         (c1 <= 1 and co == 0 and c2 <= 1):
        label = 'hard'
    else:
        label = 'extra'

    return label, c1, c2, co


def parse_and_label(sql: str) -> tuple[str | None, int, int, int]:
    """
    Parse SQL dengan sqlglot, jalankan eval_hardness.
    Return (label, c1, c2, co) — label=None jika parse gagal.
    """
    try:
        tree = sqlglot.parse_one(sql, dialect='sqlite')
        return eval_hardness(tree)
    except Exception:
        return None, 0, 0, 0


def components_description(c1: int, c2: int, co: int) -> str:
    """Human-readable summary komponen untuk log dan feedback prompt."""
    parts = [f"c1={c1} (clauses/joins)"]
    parts.append(f"c2={c2} (nested/set-ops)")
    parts.append(f"co={co} (multi-agg/col/cond/group)")
    return ", ".join(parts)


# ==============================================================================
# COMPONENT DIAGNOSIS — untuk ICRL feedback yang tepat sasaran
# ==============================================================================

def diagnose_gap(label: str, target: str, c1: int, c2: int, co: int) -> str:
    """
    Bandingkan label aktual vs target, lalu beri instruksi spesifik
    berdasarkan komponen mana yang kurang/berlebih.
    Ini yang membuat ICRL feedback informatif per-komponen,
    bukan sekedar "add complexity".
    """
    if label == target:
        return "Query already meets target. No change needed."

    target_cfg = DIFFICULTY_CONFIG[target]["target_components"]
    tips = []

    if target == "easy":
        if c1 > 1:
            tips.append(f"Remove {c1 - 1} clause(s) — keep at most 1 from: WHERE/ORDER BY/LIMIT/JOIN.")
        if c2 > 0:
            tips.append("Remove all subqueries and set operations (UNION/INTERSECT/EXCEPT).")
        if co > 0:
            tips.append("Use only 1 SELECT column, 1 aggregate max, and simplify WHERE to 1 condition.")

    elif target == "medium":
        if c2 > 0:
            tips.append("Remove all subqueries and set operations — medium requires c2=0.")
        if c1 < 1:
            tips.append("Add at least 1 meaningful clause: GROUP BY, JOIN, or WHERE.")
        if c1 > 2:
            tips.append(f"Simplify: c1={c1} is too high for medium — reduce JOINs/clauses to ≤2.")
        if co == 0:
            tips.append("Add 1 aggregate function (COUNT/SUM/AVG) or a second SELECT column.")

    elif target == "hard":
        if c2 > 1:
            tips.append("Use at most 1 subquery — remove excess nested SQL.")
        if c2 == 0 and c1 < 2:
            tips.append(
                "Hard (no-subquery path) needs c1=2..3. "
                "Add clauses: e.g. JOIN + GROUP BY + HAVING."
            )
        if c2 == 0 and c1 > 3:
            tips.append(f"Too many clauses (c1={c1}) for hard without subquery — simplify to c1≤3.")
        if c2 == 1 and c1 > 1:
            tips.append(
                "Hard (subquery path): with c2=1, outer query should be simple (c1≤1). "
                "Remove outer GROUP BY/JOIN."
            )

    elif target == "extra":
        if c2 == 0:
            tips.append(
                "Extra hard requires at least 1 subquery in WHERE (IN/EXISTS) "
                "or a set operation (UNION/INTERSECT/EXCEPT). Add one."
            )
        if c2 >= 1 and c1 <= 1 and co == 0:
            tips.append(
                "With c2=1, outer query is too simple. "
                "Add JOIN or GROUP BY to outer query, or add a second subquery."
            )

    if not tips:
        tips.append(
            f"Current: label={label} c1={c1} c2={c2} co={co}. "
            f"Restructure SQL to match target='{target}'."
        )

    return " | ".join(tips)


# ==============================================================================
# EVENT LOGGER
# ==============================================================================

class EventLogger:
    def __init__(self, log_path: str):
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self._write({
            "event": "SESSION_START",
            "timestamp": self._now(),
            "output_file": OUTPUT_FILE,
            "target_total": TARGET_TOTAL_DATA,
            "scoring_method": "Spider eval_hardness via sqlglot (c1/c2/co)",
            "difficulty_config": {
                k: {
                    "quota_pct": v["quota_pct"],
                    "target_components": v["target_components"],
                }
                for k, v in DIFFICULTY_CONFIG.items()
            },
        })

    @staticmethod
    def _now() -> str:
        return datetime.datetime.now().isoformat(timespec='milliseconds')

    def _write(self, record: dict):
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def log_generated(self, item_id: int, db_id: str, target_diff: str,
                      actual_diff: str, c1: int, c2: int, co: int,
                      attempt: int, sql: str, question: str, was_refined: bool):
        self._write({
            "event": "ACCEPTED",
            "timestamp": self._now(),
            "item_id": item_id,
            "db_id": db_id,
            "target_difficulty": target_diff,
            "actual_difficulty": actual_diff,
            "redirected": target_diff != actual_diff,
            "components": {"c1": c1, "c2": c2, "co": co},
            "attempt_number": attempt,
            "was_refined": was_refined,
            "question_preview": question[:120],
            "sql_preview": sql[:200],
        })

    def log_refinement(self, item_id: int, db_id: str, target_diff: str,
                       attempt: int, old_label: str,
                       c1: int, c2: int, co: int, old_sql: str, gap_diagnosis: str):
        self._write({
            "event": "REFINEMENT_TRIGGERED",
            "timestamp": self._now(),
            "item_id": item_id,
            "db_id": db_id,
            "target_difficulty": target_diff,
            "attempt_number": attempt,
            "current_label": old_label,
            "components_before": {"c1": c1, "c2": c2, "co": co},
            "sql_before_refine": old_sql[:200],
            "gap_diagnosis": gap_diagnosis,
        })

    def log_redirect(self, item_id: int, db_id: str, target_diff: str,
                     actual_diff: str, c1: int, c2: int, co: int,
                     attempt: int, sql: str):
        self._write({
            "event": "REDIRECTED",
            "timestamp": self._now(),
            "item_id": item_id,
            "db_id": db_id,
            "target_difficulty": target_diff,
            "redirected_to": actual_diff,
            "components": {"c1": c1, "c2": c2, "co": co},
            "attempt_number": attempt,
            "sql_preview": sql[:200],
        })

    def log_rejected(self, item_id: int, db_id: str, target_diff: str,
                     reason: str, attempt: int,
                     c1: int = None, c2: int = None, co: int = None,
                     sql: str = None, detail: str = ""):
        self._write({
            "event": "REJECTED",
            "timestamp": self._now(),
            "item_id": item_id,
            "db_id": db_id,
            "target_difficulty": target_diff,
            "reject_reason": reason,
            "attempt_number": attempt,
            "components": {"c1": c1, "c2": c2, "co": co},
            "sql_preview": sql[:200] if sql else None,
            "detail": detail,
        })

    def log_session_end(self, collected: dict, stats: dict, elapsed_min: float):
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
                    col_raw = row.get('original_column_name') or row.get('Field') or ''
                    desc_raw = row.get('column_description') or row.get('Description') or ''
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
                self.G.add_node(t_node, type="table", label=table_name, db_id=db_id)

            for c_idx, (t_idx, col_name) in enumerate(col_names):
                if t_idx == -1:
                    continue
                table_name = tables[t_idx]
                col_node = f"{db_id}.{table_name}.{col_name}"
                key = f"{table_name}.{col_name}".lower()
                desc = self.semantic_map.get(key, '')
                self.G.add_node(col_node, type="column", label=col_name, description=desc)
                t_node = f"{db_id}.{table_name}"
                self.G.add_edge(t_node, col_node, relation="type_2_containment")
                col_idx_map[c_idx] = (t_node, col_node)

            for (src_idx, tgt_idx) in fks:
                if src_idx in col_idx_map and tgt_idx in col_idx_map:
                    src_t, _ = col_idx_map[src_idx]
                    tgt_t, _ = col_idx_map[tgt_idx]
                    self.G.add_edge(src_t, tgt_t, relation="type_3_fk")
                    self.G.add_edge(tgt_t, src_t, relation="type_3_fk")

        print(f"[INIT] Graf selesai: {self.G.number_of_nodes()} nodes, {self.G.number_of_edges()} edges.")
        return self.G


# ==============================================================================
# RANDOM WALK GENERATOR
# ==============================================================================

class RandomWalkGenerator:
    def __init__(self, graph):
        self.G = graph

    def generate_walk(self, db_id):
        tables = [n for n, a in self.G.nodes(data=True)
                  if a['type'] == 'table' and n.startswith(f"{db_id}.")]
        if not tables:
            return []
        curr = random.choice(tables)
        path = [curr]
        target_depth = random.choice([2, 3, 4])

        for _ in range(target_depth - 1):
            neis = [t for _, t, a in self.G.out_edges(curr, data=True)
                    if a.get('relation') == 'type_3_fk']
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

            if has_db:
                try:
                    conn = sqlite3.connect(db_path)
                    cursor = conn.cursor()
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
# REWARD VALIDATOR — Component-Based (replaces keyword-weight scoring)
# ==============================================================================

class RewardValidator:
    """
    Menggantikan keyword-weight scoring dengan eval_hardness dari Spider.
    Interface utama: evaluate(sql) → (label, c1, c2, co)
    """

    @staticmethod
    def evaluate(sql: str) -> tuple[str | None, int, int, int]:
        """
        Parse SQL dan kembalikan (label, c1, c2, co).
        label=None jika SQL tidak bisa di-parse sqlglot.
        """
        return parse_and_label(sql)


# ==============================================================================
# QWEN GENERATOR — Component-Aware Prompts + Per-Component Feedback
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
            trust_remote_code=True,
        )
        self.model.eval()
        print(f"[AI] Model siap | Device: {next(self.model.parameters()).device}")

    def _clean_output_to_json(self, text: str) -> dict | None:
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

    def _generate(self, prompt: str) -> dict | None:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a SQLite Expert. Output JSON ONLY. "
                    "DO NOT think step-by-step. Start directly with {."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        text_input = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )

        inputs = self.tokenizer([text_input], return_tensors="pt").to(self.model.device)
        generate_kwargs = {k: v for k, v in GENERATION_CONFIG.items() if v is not None}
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

    def generate_targeted(self, context: str, target_difficulty: str) -> dict | None:
        """
        Generate SQL yang menarget label difficulty tertentu.
        Instruksi berbasis komponen (c1/c2/co), bukan keyword mentah.
        """
        cfg = DIFFICULTY_CONFIG[target_difficulty]
        hint = cfg["hint"]
        comp = cfg["target_components"]

        # Bangun penjelasan komponen untuk model
        comp_explain = _build_component_explanation(target_difficulty, comp)

        prompt = f"""You are an expert SQLite developer generating training data for a Text-to-SQL model.

[SCHEMA CONTEXT]
{context}

[TASK]
Generate a JSON object with keys: "question", "sql", "evidence".
Target Difficulty: {target_difficulty.upper()}

[DIFFICULTY DEFINITION — Spider eval_hardness components]
A SQL query is scored by 3 structural components:
  c1 = number of top-level clauses/joins: WHERE(+1), GROUP BY(+1), ORDER BY(+1),
       LIMIT(+1), each outer JOIN(+1), each OR in WHERE/HAVING(+1), each LIKE(+1)
  c2 = number of nested SQLs: each subquery in WHERE (IN/EXISTS) (+1),
       each UNION/INTERSECT/EXCEPT (+1)
  co = structural complexity: >1 aggregate functions(+1), >1 SELECT columns(+1),
       >1 WHERE conditions(+1), >1 GROUP BY columns(+1)

Label rules (exact, from Spider evaluation.py):
  easy   : c1<=1  AND co==0 AND c2==0
  medium : (co<=2 AND c1<=1 AND c2==0) OR (c1<=2 AND co<2 AND c2==0)
  hard   : (co>2 AND c1<=2 AND c2==0) OR (2<c1<=3 AND co<=2 AND c2==0)
            OR (c1<=1 AND co==0 AND c2<=1)
  extra  : everything else (typically c2>=1 with elevated c1 or co)

[TARGET COMPONENT PROFILE for '{target_difficulty}']
{comp_explain}
Constraint hint: {hint}

[CRITICAL SQLITE RULES — MUST FOLLOW]
1. DIALECT: Use ONLY standard SQLite syntax.
   FORBIDDEN: ILIKE (use LIKE), FULL OUTER JOIN, RIGHT JOIN, STRING_AGG (use GROUP_CONCAT),
              TOP (use LIMIT), MySQL-style LIMIT (offset, count).
2. QUOTING: Wrap table/column names in backticks (`) if they contain spaces, hyphens,
            or special characters. Backticks are always safe in SQLite.
3. NO HALLUCINATION: Use ONLY columns and tables from [SCHEMA CONTEXT].
4. OUTPUT FORMAT: Return ONLY raw JSON. No markdown, no explanations.

[EVIDENCE REQUIREMENT]
Explain abbreviations and value mappings (e.g., "std = student, M = Male").

[OUTPUT EXAMPLE]
{{"question": "...", "sql": "SELECT `col` FROM `table` WHERE ...", "evidence": "..."}}

Generate the JSON now:"""

        result = self._generate(prompt)

        if result and 'sql' in result:
            if not result.get('evidence') or not result['evidence'].strip():
                result['evidence'] = self._auto_generate_evidence(result['sql'], context)

        return result

    def generate_refinement(
        self,
        context: str,
        old_q: str,
        old_sql: str,
        old_label: str,
        target_difficulty: str,
        c1: int,
        c2: int,
        co: int,
    ) -> dict | None:
        """
        Refinement prompt berbasis komponen.
        Memberitahu model PERSIS komponen mana yang salah dan apa yang harus diubah.
        """
        gap = diagnose_gap(old_label, target_difficulty, c1, c2, co)
        cfg = DIFFICULTY_CONFIG[target_difficulty]
        comp = cfg["target_components"]
        comp_explain = _build_component_explanation(target_difficulty, comp)

        prompt = f"""[SCHEMA]
{context}

[TASK] The SQL below is labeled '{old_label}' but you must produce '{target_difficulty}' difficulty.

[COMPONENT DIAGNOSIS]
Current components: c1={c1} (clauses/joins), c2={c2} (nested SQLs), co={co} (multi-agg/col/cond)
Required for '{target_difficulty}':
{comp_explain}
Specific fix needed: {gap}

[OLD QUESTION] {old_q}
[OLD SQL] {old_sql}

[INSTRUCTION]
Rewrite the SQL to match the '{target_difficulty}' component profile.
Change the question to match the new SQL.
Keep the schema — do NOT invent columns.

[CRITICAL SQLITE RULES]
Backtick all identifiers with spaces/hyphens. No ILIKE, RIGHT JOIN, FULL OUTER JOIN, STRING_AGG.

[OUTPUT] JSON only: {{"question":"...","sql":"SELECT...","evidence":"..."}}"""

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
        abbr_map = {
            'std': 'student', 'dept': 'department', 'prof': 'professor',
            'crs': 'course', 'enr': 'enrollment', 'sem': 'semester',
            'yr': 'year', 'id': 'identifier', 'num': 'number',
        }
        return abbr_map.get(abbr.lower(), abbr)


# ==============================================================================
# HELPER — Build component explanation string for prompts
# ==============================================================================

def _build_component_explanation(target: str, comp: dict) -> str:
    """
    Terjemahkan target_components dict menjadi kalimat yang actionable untuk model.
    """
    lines = []
    if "c1_max" in comp:
        lines.append(f"  c1 must be ≤ {comp['c1_max']} (at most {comp['c1_max']} clause/join)")
    if "c1_range" in comp:
        lo, hi = comp["c1_range"]
        lines.append(f"  c1 should be {lo}..{hi} ({lo} to {hi} clauses/joins)")
    if "c1_or_co_elevated" in comp:
        lines.append("  c1 or co should be elevated (query must have outer complexity beyond c2)")
    if "c2" in comp:
        lines.append(f"  c2 must be exactly {comp['c2']} (no nested SQL)" if comp["c2"] == 0
                     else f"  c2 must be {comp['c2']}")
    if "c2_max" in comp:
        lines.append(f"  c2 must be ≤ {comp['c2_max']} (at most {comp['c2_max']} nested SQL)")
    if "c2_min" in comp:
        lines.append(f"  c2 must be ≥ {comp['c2_min']} (at least {comp['c2_min']} nested SQL or set op)")
    if "co" in comp:
        lines.append(f"  co must be exactly {comp['co']} (no multi-agg, single SELECT col, single WHERE cond)")
    if "co_max" in comp:
        lines.append(f"  co should be ≤ {comp['co_max']}")
    return "\n".join(lines) if lines else "  (see label rules above)"


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================

def main():
    print("=" * 70)
    print("🚀 PHASE 1: FAST DATA GENERATION (No Execution)")
    print("   Scoring: Spider eval_hardness components (c1/c2/co)")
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

    # Resume Logic — label set diubah ke Spider convention
    dataset = []
    collected = {"easy": 0, "medium": 0, "hard": 0, "extra": 0}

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
        "parse_fail_label": 0,    # sqlglot tidak bisa parse SQL
        "bucket_full_redirect": 0,
    }

    start_time = time.time()
    last_log_time = time.time()
    LOG_INTERVAL = 5.0
    item_counter = len(dataset)

    def select_target():
        """Pilih level yang paling tertinggal dari quota (proporsional)."""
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
        last_label = None
        last_c1, last_c2, last_co = 0, 0, 0
        last_sql = None

        # 2. ICRL Loop: Generate → Component Score → Assign → Refine if needed
        for attempt in range(MAX_RETRY_PER_ITEM):
            stats["attempt_total"] += 1

            # --- Generate ---
            if attempt == 0:
                data = generator.generate_targeted(context, target_diff)
            else:
                if final_data and 'question' in final_data and 'sql' in final_data:
                    # Log sebelum refine — sertakan diagnosis komponen
                    gap = diagnose_gap(last_label or "unknown", target_diff,
                                       last_c1, last_c2, last_co)
                    logger.log_refinement(
                        item_id=item_counter, db_id=current_db,
                        target_diff=target_diff, attempt=attempt,
                        old_label=last_label or "unknown",
                        c1=last_c1, c2=last_c2, co=last_co,
                        old_sql=last_sql or "",
                        gap_diagnosis=gap,
                    )
                    data = generator.generate_refinement(
                        context=context,
                        old_q=final_data['question'],
                        old_sql=final_data['sql'],
                        old_label=last_label or "unknown",
                        target_difficulty=target_diff,
                        c1=last_c1, c2=last_c2, co=last_co,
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
                    attempt=attempt, detail="Model output tidak bisa di-parse ke JSON",
                )
                final_data = None
                continue

            sql = data['sql'].strip()

            # --- Component Scoring (replaces keyword-weight calculate_score) ---
            label, c1, c2, co = validator.evaluate(sql)
            last_sql = sql

            if label is None:
                # sqlglot tidak bisa parse SQL yang dihasilkan
                stats["parse_fail_label"] += 1
                logger.log_rejected(
                    item_id=item_counter, db_id=current_db,
                    target_diff=target_diff, reason="sqlglot_parse_fail",
                    attempt=attempt, sql=sql,
                    detail="sqlglot tidak bisa parse SQL — kemungkinan sintaks tidak valid",
                )
                final_data = data
                continue

            last_label, last_c1, last_c2, last_co = label, c1, c2, co

            # --- Hybrid Assignment: label → level ---

            # Kasus 1: Label cocok dengan target — terima langsung
            if label == target_diff:
                final_data = data
                accepted_diff = target_diff
                break

            # Kasus 2: Label tidak cocok → coba redirect ke bucket yang sesuai
            # (jika bucket level yang di-assign masih ada quota)
            if collected[label] < TARGET_COUNTS[label]:
                logger.log_redirect(
                    item_id=item_counter, db_id=current_db,
                    target_diff=target_diff, actual_diff=label,
                    c1=c1, c2=c2, co=co, attempt=attempt, sql=sql,
                )
                stats["redirected"] += 1
                final_data = data
                accepted_diff = label
                break
            else:
                # Bucket redirect juga penuh → refine supaya masuk target
                stats["bucket_full_redirect"] += 1
                logger.log_rejected(
                    item_id=item_counter, db_id=current_db,
                    target_diff=target_diff, reason="redirect_bucket_full",
                    attempt=attempt, c1=c1, c2=c2, co=co, sql=sql,
                    detail=(
                        f"label='{label}' tapi bucket penuh "
                        f"({collected[label]}/{TARGET_COUNTS[label]}), "
                        f"akan refine ke '{target_diff}'"
                    ),
                )
                final_data = data
                continue

        # --- Cek apakah ada data yang diterima ---
        if final_data is None or accepted_diff is None:
            logger.log_rejected(
                item_id=item_counter, db_id=current_db,
                target_diff=target_diff, reason="max_retry_exhausted",
                attempt=MAX_RETRY_PER_ITEM,
                c1=last_c1, c2=last_c2, co=last_co, sql=last_sql,
                detail=f"Semua {MAX_RETRY_PER_ITEM} attempt habis tanpa hasil valid",
            )
            continue

        # 3. Log accepted item
        stats["accepted"] += 1
        logger.log_generated(
            item_id=item_counter, db_id=current_db,
            target_diff=target_diff, actual_diff=accepted_diff,
            c1=last_c1, c2=last_c2, co=last_co,
            attempt=attempt + 1,
            sql=final_data['sql'], question=final_data.get('question', ''),
            was_refined=was_refined,
        )

        # 4. Save Entry ke dataset
        entry = {
            "question_id": len(dataset) + 1,
            "db_id": current_db,
            "question": final_data.get('question', ''),
            "sql": final_data['sql'],
            "evidence": final_data.get('evidence', 'Auto-generated'),
            "difficulty": accepted_diff,
            "target_difficulty": target_diff,
            "was_redirected": target_diff != accepted_diff,
            "was_refined": was_refined,
            "difficulty_components": {
                "c1": last_c1,
                "c2": last_c2,
                "co": last_co,
            },
            "status": "pending_validation",
            "metadata": {
                "tables": [n.split('.')[-1] for n in path],
                "gen_attempts": attempt + 1,
                "gen_timestamp": datetime.datetime.now().isoformat(timespec='milliseconds'),
            },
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
                f"E:{collected['easy']} M:{collected['medium']} H:{collected['hard']} X:{collected['extra']} | "
                f"Redirect:{stats['redirected']} Refined:{stats['refined']} Err:{stats['parse_err']}",
                end='', flush=True,
            )
            last_log_time = now

    # Final Save
    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)

    total_time = (time.time() - start_time) / 60
    logger.log_session_end(collected=collected, stats=stats, elapsed_min=total_time)

    print("\n\n" + "=" * 70)
    print("✅ PHASE 1 COMPLETE")
    print(f"⏱  Total Time        : {total_time:.1f} minutes")
    print(f"💾 Saved Raw Data    : {OUTPUT_FILE}")
    print(f"📋 Event Log         : {LOG_FILE}")
    print(f"📊 Collected         : Easy={collected['easy']} | Medium={collected['medium']} | Hard={collected['hard']} | Extra={collected['extra']}")
    print(f"📊 Attempts          : {stats['attempt_total']}")
    print(f"   ├─ Accepted       : {stats['accepted']}")
    print(f"   ├─ Redirected     : {stats['redirected']}")
    print(f"   ├─ Refined        : {stats['refined']}")
    print(f"   ├─ Parse Error    : {stats['parse_err']}")
    print(f"   ├─ Sqlglot Fail   : {stats['parse_fail_label']}")
    print(f"   └─ Bucket Full    : {stats['bucket_full_redirect']}")
    print("\n⚠️  NEXT STEP: Run 'data_syn_validate.py' to filter invalid SQLs.")
    print("=" * 70)


if __name__ == "__main__":
    main()