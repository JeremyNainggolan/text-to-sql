import json
from pathlib import Path
from collections import defaultdict

input_file = Path(r"D:\College\TASI-2526-113\after-semhas\outputs\offline-phase\data-synthetic\phase-5\quality_valid_after_regen.json")
output_dir = input_file.parent / "split_by_status"
output_dir.mkdir(exist_ok=True)

with input_file.open("r", encoding="utf-8") as f:
    data = json.load(f)

grouped = defaultdict(list)

for item in data:
    status = item.get("status", "unknown")
    grouped[status].append(item)

for status, items in grouped.items():
    output_file = output_dir / f"{status}.json"
    with output_file.open("w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=4)

print(f"Berhasil memisahkan ke {len(grouped)} file di folder: {output_dir}")