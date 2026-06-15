import json
import re
from collections import Counter

# ── Keyword buckets berdasarkan paper ICRL ──────────────────────────────────
B1_KEYWORDS = {
    "SELECT", "FROM", "JOIN", "INNER JOIN", "LEFT JOIN", "RIGHT JOIN",
    "FULL JOIN", "CROSS JOIN", "ON", "WHERE", "ORDER BY", "DISTINCT", "LIMIT"
}

B2_KEYWORDS = {
    "INSERT", "UPDATE", "DELETE"
}

B3_KEYWORDS = {
    "AND", "OR", "NOT", "IN", "BETWEEN", "LIKE", "CASE", "WHEN", "THEN",
    "ELSE", "END", "EXISTS", "IS NULL", "IS NOT NULL"
}

B4_KEYWORDS = {
    "AVG", "SUM", "COUNT", "MIN", "MAX", "GROUP BY", "HAVING",
    "ASC", "DESC"
}

def detect_buckets(sql: str) -> set:
    """
    Deteksi bucket mana saja yang hadir dalam SQL query.
    Menggunakan word-boundary regex agar tidak false-positive
    (misal: 'SELECTS' tidak dihitung sebagai SELECT).
    """
    sql_upper = sql.upper()
    found = set()

    for kw in B1_KEYWORDS:
        if re.search(r'\b' + re.escape(kw) + r'\b', sql_upper):
            found.add("B1")
            break

    for kw in B2_KEYWORDS:
        if re.search(r'\b' + re.escape(kw) + r'\b', sql_upper):
            found.add("B2")
            break

    for kw in B3_KEYWORDS:
        if re.search(r'\b' + re.escape(kw) + r'\b', sql_upper):
            found.add("B3")
            break

    for kw in B4_KEYWORDS:
        if re.search(r'\b' + re.escape(kw) + r'\b', sql_upper):
            found.add("B4")
            break

    return found


def assign_bucket_class(sql: str) -> str:
    """
    Klasifikasi utama: B1 / B1+B3 / B1+B4 / B1+B3+B4
    Jika ada B2 (DML), ditandai terpisah.
    """
    buckets = detect_buckets(sql)

    has_b1 = "B1" in buckets
    has_b2 = "B2" in buckets
    has_b3 = "B3" in buckets
    has_b4 = "B4" in buckets

    # Query DML (INSERT/UPDATE/DELETE) — di luar skema utama
    if has_b2 and not has_b1:
        return "B2_only"

    # Skema klasifikasi utama
    if has_b1 and has_b3 and has_b4:
        return "B1+B3+B4"
    elif has_b1 and has_b4:
        return "B1+B4"
    elif has_b1 and has_b3:
        return "B1+B3"
    elif has_b1:
        return "B1"
    else:
        return "UNCLASSIFIED"


# ── Load data ────────────────────────────────────────────────────────────────
INPUT_FILE  = "phase_1_data.json"   # sesuaikan path jika perlu
OUTPUT_FILE = "phase_1_data_classified.json"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# ── Klasifikasi ──────────────────────────────────────────────────────────────
for record in data:
    sql = record.get("sql", "")
    record["bucket_class"] = assign_bucket_class(sql)

# ── Simpan hasil ─────────────────────────────────────────────────────────────
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4, ensure_ascii=False)

print(f"✅ Selesai! Hasil disimpan ke: {OUTPUT_FILE}")
print(f"   Total record: {len(data)}\n")

# ── Distribusi statistik ─────────────────────────────────────────────────────
dist = Counter(r["bucket_class"] for r in data)
print("📊 Distribusi Bucket Class:")
print(f"  {'Kelas':<15} {'Jumlah':>8}  {'%':>7}")
print(f"  {'-'*35}")
for cls in ["B1", "B1+B3", "B1+B4", "B1+B3+B4", "B2_only", "UNCLASSIFIED"]:
    count = dist.get(cls, 0)
    pct   = count / len(data) * 100
    print(f"  {cls:<15} {count:>8}  {pct:>6.2f}%")