import json
from pathlib import Path

file_json = Path(r"D:\College\TASI-2526-113\after-semhas\outputs\offline-phase\data-synthetic\phase-4\invalid_fix_merged.json")

with file_json.open("r", encoding="utf-8") as f:
	data = json.load(f)

if isinstance(data, list):
	total_data = len(data)
elif isinstance(data, dict):
	total_data = len(data)
else:
	total_data = 1  

print(f"Total data dalam JSON: {total_data}")