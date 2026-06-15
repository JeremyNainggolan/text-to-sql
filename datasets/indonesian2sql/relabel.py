"""
relabel_difficulty_v2.py
========================
Melabeli ulang field 'difficulty' pada dataset BIRD (dev.json)
menggunakan logika eval_hardness dari Spider (evaluation.py) secara persis.

Perbedaan dari versi sebelumnya:
  - TIDAK menggunakan regex
  - TIDAK menggunakan process_sql.py (tidak kompatibel dengan SQL BIRD)
  - Menggunakan sqlglot sebagai SQL parser untuk mengekstrak SQL dict
    dari AST (Abstract Syntax Tree), lalu menghitung komponen persis
    seperti count_component1(), count_component2(), count_others()
    di evaluation.py

Label output  : easy | medium | hard | extra
  (label asli Spider -- bukan simple/moderate/challenging dari BIRD)

Dependensi    : pip install sqlglot
"""

import json
import argparse
from collections import Counter, defaultdict
import sqlglot
import sqlglot.expressions as exp


# ---------------------------------------------------------------------------
# Replikasi count_component1, count_component2, count_others, eval_hardness
# dari evaluation.py -- menggunakan sqlglot AST sebagai pengganti SQL dict
# ---------------------------------------------------------------------------

def get_nestedSQL(tree):
    """
    Replikasi get_nestedSQL():
    Temukan semua nested SQL -- yaitu INTERSECT/UNION/EXCEPT
    dan subquery di dalam WHERE.
    """
    nested = []
    # Set operations: INTERSECT, UNION, EXCEPT
    for node in tree.find_all((exp.Intersect, exp.Union, exp.Except)):
        nested.append(node)
    # Subquery di dalam WHERE clause
    where = tree.find(exp.Where)
    if where:
        for subq in where.find_all(exp.Subquery):
            nested.append(subq)
    return nested


def count_component1(tree):
    """
    Replikasi count_component1(sql):
      +1 jika ada WHERE
      +1 jika ada GROUP BY
      +1 jika ada ORDER BY
      +1 jika ada LIMIT
      +(n_joins) untuk setiap JOIN di level teratas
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

    # JOIN: hitung hanya yang berada di level terluar (bukan dalam subquery)
    for join in tree.find_all(exp.Join):
        if join.find_ancestor(exp.Subquery) is None:
            count += 1

    # OR dan LIKE di WHERE dan HAVING
    for clause in [where, having]:
        if clause:
            count += len(list(clause.find_all(exp.Or)))
            count += len(list(clause.find_all(exp.Like)))

    return count


def count_component2(tree):
    """
    Replikasi count_component2(sql):
    Jumlah nested SQL (IUEN + subquery di WHERE).
    """
    return len(get_nestedSQL(tree))


def count_others(tree):
    """
    Replikasi count_others(sql):
      +1 jika total fungsi agregat (di SELECT/WHERE/GROUP/ORDER/HAVING) > 1
      +1 jika jumlah kolom SELECT > 1
      +1 jika jumlah kondisi WHERE > 1
      +1 jika jumlah kolom GROUP BY > 1
    """
    count = 0

    select_node = tree.find(exp.Select)
    where  = tree.find(exp.Where)
    group  = tree.find(exp.Group)
    order  = tree.find(exp.Order)
    having = tree.find(exp.Having)

    # Total agregat di semua klausa
    agg_count = 0
    for clause in [select_node, where, group, order, having]:
        if clause:
            agg_count += len(list(clause.find_all(exp.AggFunc)))
    if agg_count > 1:
        count += 1

    # Jumlah kolom SELECT
    if select_node and len(select_node.expressions) > 1:
        count += 1

    # Jumlah kondisi WHERE (leaf node dari AND/OR chain)
    if where:
        def count_leaf_conds(node):
            if isinstance(node, (exp.And, exp.Or)):
                return count_leaf_conds(node.left) + count_leaf_conds(node.right)
            return 1
        if count_leaf_conds(where.this) > 1:
            count += 1

    # Jumlah kolom GROUP BY
    if group and len(group.expressions) > 1:
        count += 1

    return count


def eval_hardness(tree):
    """
    Replikasi Evaluator.eval_hardness(sql) dari evaluation.py secara persis.
    Mengembalikan: label, c1, c2, co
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


# ---------------------------------------------------------------------------
# Pipeline utama
# ---------------------------------------------------------------------------

def relabel_dataset(input_path: str, output_path: str, verbose: bool = True):
    with open(input_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    old_labels = []
    new_labels = []
    errors = []

    for item in data:
        old_labels.append(item.get('difficulty', 'unknown'))
        try:
            tree = sqlglot.parse_one(item['SQL'], dialect='sqlite')
            label, c1, c2, co = eval_hardness(tree)
            item['difficulty'] = label
            item['difficulty_components'] = {
                'component1': c1,
                'component2': c2,
                'others': co,
            }
            new_labels.append(label)
        except Exception as e:
            errors.append({'question_id': item.get('question_id'), 'error': str(e)})
            new_labels.append('error')

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    if verbose:
        n = len(data)
        print("=" * 55)
        print("RELABELING SELESAI")
        print("=" * 55)
        print(f"Input  : {input_path}")
        print(f"Output : {output_path}")
        print(f"Total  : {n} items | Error parse: {len(errors)}")
        print()
        print("Distribusi label LAMA (BIRD):")
        for l in ['simple', 'moderate', 'challenging']:
            cnt = Counter(old_labels)[l]
            print(f"  {l:13s}: {cnt:5d}  ({cnt/n*100:.1f}%)")
        print()
        print("Distribusi label BARU (Spider eval_hardness):")
        for l in ['easy', 'medium', 'hard', 'extra']:
            cnt = Counter(new_labels)[l]
            print(f"  {l:13s}: {cnt:5d}  ({cnt/n*100:.1f}%)")
        print()
        print("Cross-tabulation (baris=lama, kolom=baru):")
        cross = defaultdict(Counter)
        for old, new in zip(old_labels, new_labels):
            cross[old][new] += 1
        header = f"{'':14s}" + "".join(f"{l:>9s}" for l in ['easy','medium','hard','extra'])
        print(header)
        for old in ['simple', 'moderate', 'challenging']:
            row = f"{old:14s}" + "".join(f"{cross[old][l]:>9d}" for l in ['easy','medium','hard','extra'])
            print(row)
        if errors:
            print(f"\nParse errors ({len(errors)}):")
            for e in errors[:5]:
                print(f"  question_id={e['question_id']}: {e['error']}")

    return data


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Relabel difficulty di dataset BIRD menggunakan Spider eval_hardness via sqlglot.'
    )
    parser.add_argument('--input',  '-i', default='dev.json',
                        help='Path file input (default: dev.json)')
    parser.add_argument('--output', '-o', default='dev_relabeled.json',
                        help='Path file output (default: dev_relabeled.json)')
    parser.add_argument('--quiet',  '-q', action='store_true',
                        help='Nonaktifkan output verbose')
    args = parser.parse_args()

    relabel_dataset(args.input, args.output, verbose=not args.quiet)