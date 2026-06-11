import json
import re
from collections import Counter

# ── Konfigurasi ─────────────────────────────────────────────────────────────

KEYWORD_WEIGHTS = {
    'SELECT': 1, 'FROM': 1, 'LIMIT': 1, 'AS': 1, 'AND': 1, 'OR': 1,
    'NOT': 1, 'ASC': 1, 'DESC': 1,
    'WHERE': 2, 'ORDER BY': 2, 'JOIN': 2, 'ON': 2, 'DISTINCT': 2,
    'IN': 2, 'BETWEEN': 2, 'LIKE': 2,
    'GROUP BY': 3, 'HAVING': 3, 'CASE': 3, 'COUNT': 3, 'SUM': 3,
    'AVG': 3, 'MAX': 3, 'MIN': 3,
    'EXCEPT': 4, 'INTERSECT': 4, 'UNION': 4, 'WITH': 4, 'EXISTS': 4,
}

DIFFICULTY_CONFIG = {
    "simple":      {"quota_pct": 0.30, "min_score": 4,  "max_score": 17,  "hint": "basic SELECT-WHERE"},
    "moderate":    {"quota_pct": 0.30, "min_score": 18, "max_score": 32,  "hint": "JOIN + Aggregation"},
    "challenging": {"quota_pct": 0.40, "min_score": 33, "max_score": 71,  "hint": "Subquery/CTE + HAVING"},
}

# Score → difficulty mapping (urutan dari tinggi ke rendah, greedy match)
SCORE_RANGES = [
    ("challenging", 33, 71),
    ("moderate",    18, 32),
    ("simple",       4, 17),
]

INPUT_FILE = "../../datasets/indonesian2sql/indonesian2sql.json"
OUTPUT_FILE = "../../datasets/indonesian2sql/indonesian2sql_labelled.json"

# ── Fungsi scoring ────────────────────────────────────────────────────────────


def compute_score(sql: str) -> tuple[int, dict]:
    """
    Hitung skor kesulitan suatu SQL query berdasarkan KEYWORD_WEIGHTS.
    Multi-word keywords (ORDER BY, GROUP BY, dst.) dievaluasi lebih dulu.

    Returns:
        (total_score, detail_dict)
    """
    sql_upper = sql.upper()
    detail: dict[str, int] = {}

    # Urutkan keyword dari terpanjang agar multi-word match duluan
    sorted_keywords = sorted(
        KEYWORD_WEIGHTS, key=lambda k: len(k), reverse=True)

    # Salin SQL untuk dihitung; kita mask keyword yang sudah dicocokkan
    # agar tidak double-count (mis. GROUP BY tidak dihitung lagi sebagai BY)
    masked = sql_upper

    for kw in sorted_keywords:
        # Gunakan word-boundary untuk keyword single-word,
        # dan spasi fleksibel untuk multi-word (ORDER\s+BY)
        pattern = r'\b' + r'\s+'.join(re.escape(w) for w in kw.split()) + r'\b'
        matches = re.findall(pattern, masked)
        count = len(matches)
        if count:
            detail[kw] = count
            # Mask agar tidak double-count
            masked = re.sub(pattern, ' ' * len(kw), masked)

    total = sum(KEYWORD_WEIGHTS[kw] * cnt for kw, cnt in detail.items())
    return total, detail


def score_to_difficulty(score: int) -> str:
    """Map skor ke label difficulty. Kembalikan 'unknown' jika di luar range."""
    for label, lo, hi in SCORE_RANGES:
        if lo <= score <= hi:
            return label
    return "unknown"


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Load dataset
    with open(INPUT_FILE, encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Dataset dimuat: {len(dataset)} baris\n")

    labelled = []
    score_dist: list[int] = []

    for item in dataset:
        sql = item.get("SQL", "")
        score, detail = compute_score(sql)
        diff = score_to_difficulty(score)

        labelled.append({
            **item,
            "score":      score,
            "difficulty": diff,
            "kw_detail":  detail,   # opsional: hapus baris ini jika tidak diperlukan
        })
        score_dist.append(score)

    # Simpan hasil
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(labelled, f, ensure_ascii=False, indent=2)

    # ── Ringkasan statistik ───────────────────────────────────────────────────
    diff_counter = Counter(item["difficulty"] for item in labelled)
    total = len(labelled)

    print("=" * 50)
    print(f"{'Difficulty':<14} {'Count':>6}  {'Actual %':>9}  {'Target %':>9}")
    print("-" * 50)
    for label, cfg in DIFFICULTY_CONFIG.items():
        cnt = diff_counter.get(label, 0)
        actual = cnt / total * 100
        target = cfg["quota_pct"] * 100
        print(f"{label:<14} {cnt:>6}  {actual:>8.1f}%  {target:>8.1f}%")

    unknown = diff_counter.get("unknown", 0)
    if unknown:
        print(f"{'unknown':<14} {unknown:>6}  {unknown/total*100:>8.1f}%  {'–':>9}")

    print("=" * 50)
    print(f"Score min={min(score_dist)}, max={max(score_dist)}, "
          f"mean={sum(score_dist)/len(score_dist):.1f}")
    print(f"\nHasil disimpan ke '{OUTPUT_FILE}'")


if __name__ == "__main__":
    main()
