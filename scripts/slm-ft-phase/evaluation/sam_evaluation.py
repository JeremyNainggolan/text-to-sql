import re
import os
import json
import time
import argparse
import warnings
import statistics
import torch
from tqdm import tqdm
from typing import Dict, List, Any
from collections import Counter
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# Metrics Libraries
try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None

try:
    from bert_score import score as bert_score_func
except ImportError:
    bert_score_func = None

warnings.filterwarnings("ignore")

# ==========================================
# 1. CONFIGURATION CLASS
# ==========================================
class EvalConfig:
    # Path Configuration
    BASE_MODEL     = "../../models/Phi-4-mini-instruct"
    LORA_PATH      = "outputs/sam_model/"
    TEST_DATA_PATH = "dataset/sam_data/test.json"
    OUTPUT_PATH    = "evaluation/sam_model_evaluation.json"
    
    # Generation Parameters
    MAX_NEW_TOKENS = 256
    TEMPERATURE    = 0.1 
    STOP_STRINGS   = ["<|end|>", "```\n", "\n```"]
    DEVICE         = "cuda" if torch.cuda.is_available() else "cpu"

# ==========================================
# 2. UTILITY FUNCTIONS
# ==========================================
def extract_sr(text: str) -> str:
    """Mengekstrak konten di dalam blok SR secara presisi."""
    patterns = [r'```SR\s*(.*?)(?:```|$)', r'```\s*(.*?)(?:```|$)']
    for p in patterns:
        match = re.search(p, text, re.DOTALL | re.IGNORECASE)
        if match: return match.group(1).strip()
    return text.strip()

def normalize(text: str) -> str:
    """Normalisasi teks untuk perbandingan Exact Match yang lebih adil."""
    text = text.lower()
    # Hapus tanda kurung untuk menangani variasi fungsi (misal: distinct(col) vs distinct col)
    text = text.replace("(", "").replace(")", "").replace("`", "")
    return re.sub(r'\s+', ' ', text).strip()

def get_f1(pred: str, gold: str) -> float:
    """Menghitung Token-level F1 Score."""
    p_tokens = re.findall(r'\w+', pred.lower())
    g_tokens = re.findall(r'\w+', gold.lower())
    if not p_tokens or not g_tokens: return 1.0 if p_tokens == g_tokens else 0.0
    common = Counter(p_tokens) & Counter(g_tokens)
    num_same = sum(common.values())
    if num_same == 0: return 0.0
    precision, recall = num_same / len(p_tokens), num_same / len(g_tokens)
    return 2 * (precision * recall) / (precision + recall)

# ==========================================
# 3. CORE EVALUATOR
# ==========================================
class SAMEvaluator:
    def __init__(self, config: EvalConfig):
        self.cfg = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.BASE_MODEL, trust_remote_code=True)
        if self.tokenizer.pad_token is None: self.tokenizer.pad_token = self.tokenizer.eos_token
        
        print(f"[*] Loading model: {config.BASE_MODEL}")
        base = AutoModelForCausalLM.from_pretrained(
            config.BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        print(f"[*] Merging SAM LoRA: {config.LORA_PATH}")
        self.model = PeftModel.from_pretrained(base, config.LORA_PATH).merge_and_unload()
        self.model.eval()
        
        self.rouge_scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True) if rouge_scorer else None

    def prompt_sam(self, item: Dict) -> str:
        """Format prompt khusus SAM sesuai trigger training."""
        sys = item.get("system", "You are an expert about text-to-SQL and pandas code.")
        user = item.get("instruction", "")
        
        # Trigger khusus SAM: Fill in the masked SR
        if "```SR" not in user:
            user += "\n\nNow, fill in the masked SR and give me the final SR:\n```SR\n"
        else:
            # Bersihkan placeholder [Your Answer] jika ada
            user = re.sub(r'```SR\s*$$Your Answer$$\s*```', '', user).strip()
            if not user.endswith("```SR\n"): user += "\n```SR\n"
            
        msgs = [{"role": "system", "content": sys}, {"role": "user", "content": user}]
        return self.tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.inference_mode()
    def run(self, mode="prod", num_samples=None):
        with open(self.cfg.TEST_DATA_PATH, "r") as f:
            data = json.load(f)
        
        test_data = data[:num_samples] if mode == "debug" else data
        results, all_preds, all_golds = [], [], []
        metrics_acc = {"em": 0, "f1": 0, "rougeL": 0, "latency": []}

        print(f"\n🚀 SAM EVALUATION: {mode.upper()} MODE ({len(test_data)} samples)\n")

        for idx, item in enumerate(tqdm(test_data, disable=(mode=="debug"))):
            prompt = self.prompt_sam(item)
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.cfg.DEVICE)
            
            t0 = time.perf_counter()
            outputs = self.model.generate(
                **inputs, max_new_tokens=self.cfg.MAX_NEW_TOKENS, 
                temperature=self.cfg.TEMPERATURE, do_sample=(self.cfg.TEMPERATURE > 0),
                stop_strings=self.cfg.STOP_STRINGS, tokenizer=self.tokenizer
            )
            lat = time.perf_counter() - t0
            
            gen_text = self.tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            pred_sr = extract_sr(gen_text)
            gold_sr = extract_sr(item.get("output", ""))
            
            all_preds.append(pred_sr if pred_sr else " ")
            all_golds.append(gold_sr if gold_sr else " ")

            em = 1.0 if normalize(pred_sr) == normalize(gold_sr) else 0.0
            f1 = get_f1(pred_sr, gold_sr)
            rl = self.rouge_scorer.score(gold_sr, pred_sr)['rougeL'].fmeasure if self.rouge_scorer else 0.0

            if mode == "debug":
                print(f"--- SAMPLE {idx+1} ---")
                print(f"GOLD: \033[92m{gold_sr}\033[0m")
                print(f"PRED: \033[94m{pred_sr}\033[0m")
                print(f"EM: {'✅' if em else '❌'} | F1: {f1:.4f}\n")

            metrics_acc["em"] += em
            metrics_acc["f1"] += f1
            metrics_acc["rougeL"] += rl
            metrics_acc["latency"].append(lat)
            results.append({"id": idx, "pred": pred_sr, "gold": gold_sr, "em": em, "f1": f1})

        # --- Batch BERTScore ---
        avg_bert = 0.0
        if bert_score_func and mode == "prod":
            print(f"[*] Calculating BERTScore...")
            _, _, F1 = bert_score_func(all_preds, all_golds, lang="en", device=self.cfg.DEVICE, verbose=False)
            avg_bert = F1.mean().item()

        # --- Aggregate ---
        total = len(test_data)
        summary = {
            "exact_match": round(metrics_acc["em"] / total, 4),
            "token_f1": round(metrics_acc["f1"] / total, 4),
            "rougeL": round(metrics_acc["rougeL"] / total, 4),
            "bert_f1": round(avg_bert, 4),
            "avg_latency": round(statistics.mean(metrics_acc["latency"]), 3)
        }
        
        if mode == "prod":
            os.makedirs(os.path.dirname(self.cfg.OUTPUT_PATH), exist_ok=True)
            with open(self.cfg.OUTPUT_PATH, "w") as f:
                json.dump({"summary": summary, "details": results}, f, indent=2)
            print(f"\n✅ Results saved to {self.cfg.OUTPUT_PATH}")
        
        print("\n" + "═"*40 + "\n📊 SAM FINAL SUMMARY\n" + "═"*40)
        for k, v in summary.items(): print(f"{k.upper():<15}: {v}")
        print("═"*40)

# ==========================================
# 4. MAIN
# ==========================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, choices=["debug", "prod"], default="debug")
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument("--gpu", type=str, default="4") # Sesuai CUDA_VISIBLE_DEVICES Anda
    
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    
    evaluator = SAMEvaluator(EvalConfig())
    evaluator.run(mode=args.mode, num_samples=args.samples)