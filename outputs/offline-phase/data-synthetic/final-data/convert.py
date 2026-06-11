import json
from pathlib import Path

input_path = Path(r"d:\College\TASI-2526-113\after-semhas\outputs\offline-phase\data-synthetic\final-data\valid_quality.json")

with input_path.open("r", encoding="utf-8") as f:
    data = json.load(f)

for item in data:
    source_id = item.pop("source_question_id", None)
    if source_id is not None:
        item["question_id"] = source_id
    else:
        item.pop("question_id", None)

with input_path.open("w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"Berhasil update: {input_path}")