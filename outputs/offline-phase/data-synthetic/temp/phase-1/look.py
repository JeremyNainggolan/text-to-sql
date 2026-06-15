import json
import sqlglot
import sqlglot.expressions as exp
from collections import Counter, defaultdict

# ── Komponen eval_hardness (diadopsi dari relabel.py) ───────────────────────

def count_component1(tree):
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


def count_component2(tree):
    nested = []
    for node in tree.find_all((exp.Intersect, exp.Union, exp.Except)):
        nested.append(node)
    where = tree.find(exp.Where)
    if where:
        for subq in where.find_all(exp.Subquery):
            nested.append(subq)
    return len(nested)


def count_others(tree):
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


def eval_hardness(tree):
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


# ── Load & proses ────────────────────────────────────────────────────────────

INPUT_FILE  = "phase_1_data.json"       # ganti jika perlu
OUTPUT_FILE = "final_data_spider_labeled.json"

with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    data = json.load(f)

errors = []
old_labels = []
new_labels = []

for item in data:
    old_labels.append(item.get('difficulty', 'unknown'))
    try:
        tree = sqlglot.parse_one(item['sql'], dialect='sqlite')
        label, c1, c2, co = eval_hardness(tree)
        item['spider_difficulty'] = label          # field baru, tidak overwrite
        item['spider_components'] = {
            'c1_structural': c1,
            'c2_nested':     c2,
            'co_others':     co
        }
        new_labels.append(label)
    except Exception as e:
        item['spider_difficulty'] = 'error'
        item['spider_components'] = {}
        errors.append({'question_id': item.get('question_id'), 'error': str(e)})
        new_labels.append('error')

with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

# ── Laporan ──────────────────────────────────────────────────────────────────

n = len(data)
print("=" * 55)
print(f"Total  : {n} | Parse error: {len(errors)}")
print()

print("Distribusi label LAMA (difficulty field):")
for l in ['simple', 'moderate', 'challenging', 'unknown']:
    cnt = Counter(old_labels)[l]
    if cnt: print(f"  {l:15s}: {cnt:5d}  ({cnt/n*100:.1f}%)")

print()
print("Distribusi label BARU (Spider eval_hardness):")
for l in ['easy', 'medium', 'hard', 'extra', 'error']:
    cnt = Counter(new_labels)[l]
    if cnt: print(f"  {l:15s}: {cnt:5d}  ({cnt/n*100:.1f}%)")

print()
print("Cross-tabulation (baris=lama, kolom=baru):")
cross = defaultdict(Counter)
for old, new in zip(old_labels, new_labels):
    cross[old][new] += 1

new_cols = ['easy', 'medium', 'hard', 'extra']
print(f"{'':17s}" + "".join(f"{l:>9s}" for l in new_cols))
for old in ['simple', 'moderate', 'challenging']:
    row = f"{old:17s}" + "".join(f"{cross[old][l]:>9d}" for l in new_cols)
    print(row)

print()
print(f"Output disimpan ke: {OUTPUT_FILE}")