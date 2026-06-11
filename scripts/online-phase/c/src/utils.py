import os
import json
import sqlite3
import time
from contextlib import contextmanager


def extract_schema(db_path):
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    schema = {}
    fk_relations = []
    fk_set = set()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [t[0]
              for t in cursor.fetchall() if not t[0].startswith("sqlite_")]

    for table in tables:
        cursor.execute(f"PRAGMA table_info('{table}');")
        columns = cursor.fetchall()

        schema[table] = []

        for col in columns:
            col_name = col[1]
            col_type = col[2]
            is_pk = col[5] == 1

            schema[table].append({
                "name": col_name,
                "type": col_type,
                "pk": is_pk
            })

        cursor.execute(f"PRAGMA foreign_key_list('{table}');")
        fks = cursor.fetchall()

        for fk in fks:
            from_col = fk[3]
            to_table = fk[2]
            to_col = fk[4]

            if to_col is None or to_col == "":
                continue

            key = (table, from_col, to_table, to_col)

            if key in fk_set:
                continue
            fk_set.add(key)

            fk_relations.append({
                "from_table": table,
                "from_column": from_col,
                "to_table": to_table,
                "to_column": to_col
            })

    conn.close()
    return schema, fk_relations


def format_for_prompt(schema, fk_relations):
    flat_schema = []
    column_desc = []

    for table, cols in schema.items():
        for col in cols:
            name = col["name"]
            dtype = col["type"]
            pk = " [PK]" if col["pk"] else ""

            flat_schema.append(f"{table}.{name}")
            column_desc.append(f"# {table}.{name}: {dtype}{pk}")

    fk_dict = {}
    for fk in fk_relations:
        key = f"{fk['from_table']}.{fk['from_column']}"
        val = f"{fk['to_table']}.{fk['to_column']}"
        fk_dict[key] = val

    return flat_schema, column_desc, fk_dict


def get_highlighted_schema(schema_dict: dict, generated_sql: str) -> list:
    """
    Ambil highlighted schema — hanya tabel dan kolom yang benar-benar
    muncul di dalam generated_sql.

    Cara kerja:
      1. Kumpulkan semua nama tabel dari schema_dict yang ada di SQL  → filtered_tables
      2. Kumpulkan semua nama kolom dari schema_dict yang ada di SQL  → filtered_columns
      3. Untuk setiap kolom yang lolos, ambil pasangan (table, column)
         hanya jika tabelnya juga ada di filtered_tables              → final_columns

    Args:
        schema_dict    : dict hasil extract_schema()
                         format: { table_name: [{"name": col, ...}, ...] }
        generated_sql  : string SQL yang sudah di-generate (initial SQL)

    Returns:
        highlighted : list of str  ["table.column", ...]
                      hanya berisi kolom yang relevan dengan SQL
    """
    # Bangun flat list [table_name, col_name] dari schema_dict
    # (setara column_names_list di kode asli)
    column_names_list = []
    for table, cols in schema_dict.items():
        for col in cols:
            column_names_list.append([table, col["name"]])

    table_names_list = list(schema_dict.keys())
    pure_column_names = [c[1] for c in column_names_list]

    # Step 1: filter tabel yang muncul di SQL
    filtered_tables = list({t for t in table_names_list if t in generated_sql})

    # Step 2: filter kolom yang muncul di SQL
    filtered_columns = list(
        {c for c in pure_column_names if c in generated_sql})

    # Step 3: pasangkan kolom dengan tabelnya, hanya jika tabel juga lolos
    def find_table_for_column(col_name):
        return [tc for tc in column_names_list if tc[1] == col_name]

    final_columns = []
    for col in filtered_columns:
        for table_col in find_table_for_column(col):
            if table_col[0] in filtered_tables:
                final_columns.append(table_col)

    # Kembalikan sebagai list "table.column"
    highlighted = [f"{tc[0]}.{tc[1]}" for tc in final_columns]

    # Fallback: jika tidak ada yang cocok, kembalikan full flat schema
    if not highlighted:
        highlighted = [f"{tc[0]}.{tc[1]}" for tc in column_names_list]

    return highlighted


class PhaseTimer:
    def __init__(self):
        self.phases = {}

    @contextmanager
    def measure(self, phase_name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            if phase_name in self.phases:
                self.phases[phase_name] += elapsed
            else:
                self.phases[phase_name] = elapsed
