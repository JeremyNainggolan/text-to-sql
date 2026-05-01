import os
import json
import sqlite3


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
