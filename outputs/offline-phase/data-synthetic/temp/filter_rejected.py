import json

INPUT_JSONL   = "./re-generated-data/regenerated_log.jsonl"
INPUT_INVALID = "./re-generated-data/invalid_fix_merged.json"
OUTPUT_JSON   = "./re-generated-data/invalid_fix_merged_failed.json"

META_EVENTS = {"REGEN_SESSION_START", "REGEN_SESSION_END"}

# 1. Load semua data dari file invalid (lookup by question_id)
with open(INPUT_INVALID, "r", encoding="utf-8") as f:
    invalid_data = json.load(f)

invalid_lookup = {item["question_id"]: item for item in invalid_data}

# 2. Kumpulkan semua question_id yang non-ACCEPTED dari log
failed_entries = []
not_found = []

with open(INPUT_JSONL, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        log = json.loads(line)
        event = log.get("event", "")

        if event in META_EVENTS or event == "ACCEPTED":
            continue

        qid = log.get("question_id")
        if qid in invalid_lookup:
            # Ambil data lengkap dari invalid.json, tambah info log
            entry = dict(invalid_lookup[qid])
            entry["regen_event"]     = event
            entry["regen_timestamp"] = log.get("timestamp")
            entry["regen_reason"]    = log.get("reason")
            failed_entries.append(entry)
        else:
            not_found.append(qid)

# 3. Simpan hasil
with open(OUTPUT_JSON, "w", encoding="utf-8") as out:
    json.dump(failed_entries, out, indent=2, ensure_ascii=False)

print(f"Selesai! Total item gagal: {len(failed_entries)}")
if not_found:
    print(f"  [WARNING] question_id tidak ditemukan di invalid.json: {not_found}")

print(f"\nOutput: {OUTPUT_JSON}")