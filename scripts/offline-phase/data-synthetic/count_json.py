import json

file_path = r"d:\College\TASI-2526-113\after-semhas\outputs\offline-phase\data-synthetic\phase-4\phase_4_valid.json"

with open(file_path, 'r', encoding='utf-8') as f:
    data = json.load(f)
    print(f"Jumlah data: {len(data)}")
