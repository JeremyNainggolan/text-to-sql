import json
import os
import sqlite3
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================================
# CONFIG
# ==========================================
MODEL_ID = "../../../models/Qwen3-32B"

INPUT_FILE = "../../../outputs/offline-knowledge-construction/after-semhas/data-synthetic/validate/valid_batch_2.json"

OUTPUT_APPROVED = "../../../outputs/offline-knowledge-construction/after-semhas/data-synthetic/final/approved_batch_2.json"
OUTPUT_REVIEW = "../../../outputs/offline-knowledge-construction/after-semhas/data-synthetic/final/review_batch_2.json"

DB_FOLDER = "../../../dataset/train/train/train_databases"

SAVE_EVERY = 50
VOTE_COUNT = 3

# ==========================================
# DEVICE SETUP (GPU 1 via ENV)
# ==========================================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

print(f"Using device: {device}")

# ==========================================
# LOAD MODEL
# ==========================================
print(f"Memuat model dari {MODEL_ID}...")

torch.cuda.empty_cache()

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    trust_remote_code=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    device_map="auto",   # 🔥 biarkan auto
    torch_dtype=torch.float16,
    trust_remote_code=True
)

model.eval()

# ==========================================
# LOAD DATA
# ==========================================
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    data = json.load(f)

print(f"\nTotal data: {len(data)}\n")

# ==========================================
# SCHEMA
# ==========================================


def extract_schema_ddl(db_id):
    db_path = os.path.join(DB_FOLDER, db_id, f"{db_id}.sqlite")

    if not os.path.exists(db_path):
        return "[ERROR] DB NOT FOUND"

    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()

        cursor.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL;")
        schema = "\n".join([row[0] for row in cursor.fetchall()])

        conn.close()

        return schema[:800] if schema.strip() else "[EMPTY SCHEMA]"

    except Exception as e:
        return f"[ERROR] {e}"

# ==========================================
# INFERENCE
# ==========================================


def run_inference(prompt):
    system_msg = (
        "You are a strict SQL validator.\n"
        "Answer ONLY YES or NO.\n"
        "No explanation."
    )

    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": prompt}
    ]

    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # bypass thinking
    text += "<think>\nDone\n</think>\n"

    inputs = tokenizer([text], return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=3,
            do_sample=True,
            temperature=0.3
        )

    outputs = [
        out[len(inp):] for inp, out in zip(inputs.input_ids, outputs)
    ]

    return tokenizer.batch_decode(outputs, skip_special_tokens=True)[0].strip()

# ==========================================
# PARSER
# ==========================================


def parse_response(resp):
    resp = resp.upper()

    if "YES" in resp:
        return True
    elif "NO" in resp:
        return False
    else:
        return False

# ==========================================
# VOTING
# ==========================================


def vote_decision(prompt):
    votes = []

    for _ in range(VOTE_COUNT):
        response = run_inference(prompt)
        decision = parse_response(response)
        votes.append(decision)

    yes_count = sum(votes)

    return yes_count >= 2, votes


# ==========================================
# MAIN LOOP
# ==========================================
approved_data = []
review_data = []

for i, item in enumerate(data):
    question = item.get("question", "")
    sql = item.get("sql", "")
    db_id = item.get("db_id", "")

    schema = extract_schema_ddl(db_id)

    prompt = f"""Question:
{question}

SQL:
{sql}

Schema:
{schema}

Answer YES or NO:"""

    final_decision, votes = vote_decision(prompt)

    item["votes"] = votes
    item["llm_judge"] = "approved" if final_decision else "review"

    if final_decision:
        approved_data.append(item)
    else:
        review_data.append(item)

    print(f"[{i+1}/{len(data)}] votes={votes} → {item['llm_judge']}")

    # SAVE PER 50
    if (i + 1) % SAVE_EVERY == 0:
        print(f"\n💾 Saving checkpoint {i+1}...")

        with open(OUTPUT_APPROVED, "w", encoding="utf-8") as f:
            json.dump(approved_data, f, indent=2, ensure_ascii=False)

        with open(OUTPUT_REVIEW, "w", encoding="utf-8") as f:
            json.dump(review_data, f, indent=2, ensure_ascii=False)

# FINAL SAVE
print("\n💾 Final saving...")

with open(OUTPUT_APPROVED, "w", encoding="utf-8") as f:
    json.dump(approved_data, f, indent=2, ensure_ascii=False)

with open(OUTPUT_REVIEW, "w", encoding="utf-8") as f:
    json.dump(review_data, f, indent=2, ensure_ascii=False)

print("\n===== SELESAI =====")
print(f"Total     : {len(data)}")
print(f"Approved  : {len(approved_data)}")
print(f"Review    : {len(review_data)}")
