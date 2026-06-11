import json
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_FILE = "dev.json"
OUTPUT_REPORT = "sql_token_report.txt"

# ============================================================
# TOKENIZER FUNCTION
# ============================================================

def tokenize_sql(sql: str):
    """
    Tokenize SQL query based on whitespace and symbols.
    """

    # Separate operators and punctuation
    sql = re.sub(r'([(),=*<>/+.-])', r' \1 ', sql)

    # Normalize spaces
    sql = re.sub(r'\s+', ' ', sql).strip()

    # Split into tokens
    tokens = sql.split()

    return tokens


# ============================================================
# DIFFICULTY CLASSIFICATION
# ============================================================

def classify_difficulty(token_length: int):
    """
    Difficulty classification:
    < 80      -> Easy
    80 - 159  -> Medium
    >= 160    -> Hard
    """

    if token_length < 80:
        return "Easy"
    elif 80 <= token_length <= 159:
        return "Medium"
    else:
        return "Hard"


# ============================================================
# PERCENTILE FUNCTION
# ============================================================

def percentile(data, p):
    """
    Calculate percentile manually.

    Example:
    percentile(data, 25)
    percentile(data, 50)
    percentile(data, 75)
    """

    if not data:
        return None

    data = sorted(data)

    k = (len(data) - 1) * (p / 100)
    f = int(k)
    c = min(f + 1, len(data) - 1)

    if f == c:
        return data[int(k)]

    d0 = data[f] * (c - k)
    d1 = data[c] * (k - f)

    return round(d0 + d1, 2)


# ============================================================
# LOAD DATASET
# ============================================================

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

# ============================================================
# PROCESSING
# ============================================================

results = []

difficulty_counter = Counter()
token_lengths = []

for item in data:

    sql_query = item.get("SQL", "")

    tokens = tokenize_sql(sql_query)
    token_count = len(tokens)

    predicted_difficulty = classify_difficulty(token_count)

    token_lengths.append(token_count)

    results.append({
        "question_id": item.get("question_id"),
        "db_id": item.get("db_id"),
        "token_count": token_count,
        "predicted_difficulty": predicted_difficulty,
        "original_difficulty": item.get("difficulty"),
        "sql": sql_query
    })

    difficulty_counter[predicted_difficulty] += 1

# ============================================================
# TOKEN DISTRIBUTION ANALYSIS
# ============================================================

sorted_tokens = sorted(token_lengths)

p25 = percentile(sorted_tokens, 25)
p50 = percentile(sorted_tokens, 50)
p75 = percentile(sorted_tokens, 75)
p90 = percentile(sorted_tokens, 90)
p95 = percentile(sorted_tokens, 95)

# Suggested threshold calculation
# Example:
# Easy   : <= P50
# Medium : P50 - P90
# Hard   : > P90

suggested_easy_threshold = p50
suggested_medium_threshold = p90

# ============================================================
# SUMMARY STATISTICS
# ============================================================

summary = {
    "total_queries": len(results),
    "average_token_length": round(mean(token_lengths), 2),
    "median_token_length": median(token_lengths),
    "minimum_token_length": min(token_lengths),
    "maximum_token_length": max(token_lengths),
    "easy_queries": difficulty_counter["Easy"],
    "medium_queries": difficulty_counter["Medium"],
    "hard_queries": difficulty_counter["Hard"],
}

# ============================================================
# GENERATE REPORT
# ============================================================

with open(OUTPUT_REPORT, "w", encoding="utf-8") as report:

    report.write("=====================================================\n")
    report.write("SQL TOKEN LENGTH ANALYSIS REPORT\n")
    report.write("=====================================================\n\n")

    # --------------------------------------------------------
    # RULES
    # --------------------------------------------------------

    report.write("DEFAULT DIFFICULTY RULES\n")
    report.write("-----------------------------------------------------\n")
    report.write("Easy   : token length < 80\n")
    report.write("Medium : 80 <= token length <= 159\n")
    report.write("Hard   : token length >= 160\n\n")

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    report.write("SUMMARY STATISTICS\n")
    report.write("-----------------------------------------------------\n")
    report.write(f"Total Queries            : {summary['total_queries']}\n")
    report.write(f"Average Token Length     : {summary['average_token_length']}\n")
    report.write(f"Median Token Length      : {summary['median_token_length']}\n")
    report.write(f"Minimum Token Length     : {summary['minimum_token_length']}\n")
    report.write(f"Maximum Token Length     : {summary['maximum_token_length']}\n")
    report.write(f"Easy Queries             : {summary['easy_queries']}\n")
    report.write(f"Medium Queries           : {summary['medium_queries']}\n")
    report.write(f"Hard Queries             : {summary['hard_queries']}\n\n")

    # --------------------------------------------------------
    # TOKEN DISTRIBUTION
    # --------------------------------------------------------

    report.write("TOKEN DISTRIBUTION ANALYSIS\n")
    report.write("-----------------------------------------------------\n")
    report.write(f"25th Percentile (P25)    : {p25}\n")
    report.write(f"50th Percentile (Median) : {p50}\n")
    report.write(f"75th Percentile (P75)    : {p75}\n")
    report.write(f"90th Percentile (P90)    : {p90}\n")
    report.write(f"95th Percentile (P95)    : {p95}\n\n")

    # --------------------------------------------------------
    # THRESHOLD RECOMMENDATION
    # --------------------------------------------------------

    report.write("SUGGESTED DATA-DRIVEN THRESHOLD\n")
    report.write("-----------------------------------------------------\n")
    report.write("Based on token distribution:\n\n")

    report.write(f"Easy   : token length <= {suggested_easy_threshold}\n")
    report.write(
        f"Medium : {suggested_easy_threshold + 1} "
        f"to {suggested_medium_threshold}\n"
    )
    report.write(
        f"Hard   : token length > {suggested_medium_threshold}\n\n"
    )

    # --------------------------------------------------------
    # RAW TOKEN VALUES
    # --------------------------------------------------------

    report.write("ALL TOKEN LENGTH VALUES\n")
    report.write("-----------------------------------------------------\n")

    report.write(", ".join(map(str, sorted_tokens)))
    report.write("\n\n")

    # --------------------------------------------------------
    # DETAILED ANALYSIS
    # --------------------------------------------------------

    report.write("DETAILED QUERY ANALYSIS\n")
    report.write("=====================================================\n\n")

    for r in results:

        report.write(f"Question ID            : {r['question_id']}\n")
        report.write(f"Database ID            : {r['db_id']}\n")
        report.write(f"Token Count            : {r['token_count']}\n")
        report.write(f"Predicted Difficulty   : {r['predicted_difficulty']}\n")
        report.write(f"Original Difficulty    : {r['original_difficulty']}\n")
        report.write("SQL Query:\n")
        report.write(f"{r['sql']}\n")
        report.write("-" * 70 + "\n")

# ============================================================
# CONSOLE OUTPUT
# ============================================================

print("=====================================================")
print("SQL TOKEN ANALYSIS COMPLETED")
print("=====================================================")

print(f"Total Queries        : {summary['total_queries']}")
print(f"Average Tokens       : {summary['average_token_length']}")
print(f"Median Tokens        : {summary['median_token_length']}")
print(f"Min Tokens           : {summary['minimum_token_length']}")
print(f"Max Tokens           : {summary['maximum_token_length']}")

print("\nPercentiles")
print("------------------------------")
print(f"P25                  : {p25}")
print(f"P50                  : {p50}")
print(f"P75                  : {p75}")
print(f"P90                  : {p90}")
print(f"P95                  : {p95}")

print("\nSuggested Threshold")
print("------------------------------")
print(f"Easy   <= {suggested_easy_threshold}")
print(
    f"Medium  {suggested_easy_threshold + 1}"
    f" - {suggested_medium_threshold}"
)
print(f"Hard   >  {suggested_medium_threshold}")

print("\nOutput report saved to:")
print(OUTPUT_REPORT)

print("=====================================================")