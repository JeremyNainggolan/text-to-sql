# ==============================================================================
# QWEN 3-32B SQL GENERATION - NO RAG (Baseline Style)
# Schema with Samples + Structured Prompt + Per-Difficulty Latency Tracking
# ==============================================================================

import os
import json
import sqlite3
import re
import time
import warnings
import argparse
from tqdm import tqdm
from collections import defaultdict

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
warnings.filterwarnings("ignore")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rich.console import Console
from rich.table import Table

console = Console()

# ==========================================
# CONFIG
# ==========================================
PATHS = {
    "test_data":        "../../dataset/dev/dev_relabel.json",
    "databases":        "../../dataset/dev/dev_databases",
    "llm_model":        "../../models/Qwen3-32B",
    "output_pred":      "../../outputs/llm-baseline/baseline_wo_rag.json",
    "output_gold":      "../../outputs/llm-baseline/baseline_wo_rag.sql",
    "output_retrieval": "../../outputs/llm-baseline/retrieval_wo_rag.txt",
    "stats_file":       "../../outputs/llm-baseline/stats_wo_rag.txt"
}

MAX_NEW_TOKENS = 8192
NUM_SAMPLES = 1

# Generation hyperparameters
GENERATION_CONFIG = {
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0,
    "repetition_penalty": 1.05,
    "do_sample": True
}

# ==========================================
# THINKING MODE CONFIG
# ==========================================
THINKING_CONFIG = {
    "enable_thinking": True,          # Enable thinking mode
    "thinking_budget": 8192,          # Tokens for thinking
    "max_thinking_length": 8192,      # Max thinking output
}

DEBUG = False
DEBUG_SIZE = 5

# Thinking token IDs for Qwen models
THINKING_START_TOKEN = 151657         # <think> token ID
THINKING_END_TOKEN = 151658           # </think> token ID

# ==========================================
# UTILS
# ==========================================

def parse_thinking_tokens(output_ids, tokenizer):
    """
    ✅ PARSE THINKING TOKENS FROM OUTPUT
    Extract thinking content and main output separately
    Returns: (thinking_text, main_output_ids)
    """
    thinking_content = ""
    main_ids = output_ids.copy()
    
    try:
        # Look for thinking start token
        if THINKING_START_TOKEN in output_ids:
            start_idx = output_ids.index(THINKING_START_TOKEN)
            
            # Look for thinking end token
            if THINKING_END_TOKEN in output_ids[start_idx:]:
                end_idx = start_idx + output_ids[start_idx:].index(THINKING_END_TOKEN)
                
                # Extract thinking tokens
                thinking_ids = output_ids[start_idx + 1:end_idx]
                thinking_content = tokenizer.decode(thinking_ids, skip_special_tokens=True).strip()
                
                # Main output is after thinking end token
                main_ids = output_ids[end_idx + 1:]
            else:
                # No end token, everything after start is thinking
                thinking_ids = output_ids[start_idx + 1:]
                thinking_content = tokenizer.decode(thinking_ids, skip_special_tokens=True).strip()
                main_ids = []
    except:
        # If parsing fails, return original
        pass
    
    return thinking_content, main_ids


def sqlite_sanity_fix(sql):
    """Normalize SQL for SQLite compatibility"""
    sql = sql.replace("\n", " ")
    sql = re.sub(r'\bILIKE\b', 'LIKE', sql, flags=re.IGNORECASE)
    sql = re.sub(r'FULL\s+OUTER\s+JOIN', 'LEFT JOIN', sql, flags=re.IGNORECASE)
    sql = re.sub(r'RIGHT\s+JOIN', 'LEFT JOIN', sql, flags=re.IGNORECASE)
    return " ".join(sql.split())


def get_schema_with_samples(db_path, num_samples=1):
    """Get schema + sample rows (baseline style)"""
    if not os.path.exists(db_path):
        return ""
    
    try:
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [t[0] for t in cursor.fetchall()]
        
        full_schema = []
        for table in tables:
            cursor.execute(f"SELECT sql FROM sqlite_master WHERE type='table' AND name='{table}';")
            ddl = cursor.fetchone()[0]
            
            try:
                cursor.execute(f"SELECT * FROM `{table}` LIMIT {num_samples};")
                columns = [description[0] for description in cursor.description]
                rows = cursor.fetchall()
                
                sample_text = f"-- {num_samples} sample rows from {table}:\n"
                sample_text += f"-- Column headers: {columns}\n"
                for row in rows:
                    sample_text += f"-- {list(row)}\n"
            except:
                sample_text = "-- (Could not retrieve samples)\n"
            
            full_schema.append(f"{ddl}\n{sample_text}")
        
        conn.close()
        return "\n\n".join(full_schema)
    
    except Exception as e:
        return f"Error reading schema: {str(e)}"

# ==========================================
# MAIN INFERENCE CLASS
# ==========================================

class QwenBaselineInference:
    def __init__(self, debug=False):
        self.debug = debug
        console.print(f"[bold blue]Initializing Qwen 3-32B SQL Generation (No RAG)[/bold blue]")
        
        # Load LLM
        self.tokenizer = AutoTokenizer.from_pretrained(
            PATHS["llm_model"],
            trust_remote_code=True
        )
        self.llm = AutoModelForCausalLM.from_pretrained(
            PATHS["llm_model"],
            device_map="auto",
            dtype=torch.bfloat16,
            trust_remote_code=True
        )
        self.llm.eval()
        
        # Stats tracking per difficulty
        self.stats = {
            "total_queries": 0,
            "total_runtime": 0,
            "by_difficulty": defaultdict(lambda: {
                "count": 0,
                "total_time": 0,
                "generation_time": 0,
                "tokenization_time": 0,
                "schema_loading_time": 0
            })
        }

    def generate_sql(self, schema, evidence, question):
        """
        ✅ BASELINE-STYLE STRUCTURED PROMPT (No RAG, No Examples)
        """
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a world-class SQLite expert.\n"
                    "Your task is to generate a correct and executable SQL query.\n\n"
                    
                    "Follow these strict rules:\n"
                    "1. Only use tables and columns from the provided schema.\n"
                    "2. Use backticks (`) for column names with spaces or special characters.\n"
                    "3. Use evidence mappings when provided.\n"
                    "4. Do not hallucinate tables or columns.\n"
                    "5. Output ONLY the final SQL query inside a single code block.\n"
                    "6. Do NOT include explanations, comments, or reasoning in the output.\n"
                )
            },
            {
                "role": "user",
                "content": (
                    "### DATABASE SCHEMA:\n"
                    f"{schema}\n\n"
                    
                    "### EVIDENCE:\n"
                    f"{evidence}\n\n"
                    
                    "### QUESTION:\n"
                    f"{question}\n"
                )
            }
        ]
        
        # ==========================================
        # ✅ TOKENIZATION (WITH THINKING ENABLED)
        # ==========================================
        tokenization_start = time.perf_counter()
        
        text_input = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=THINKING_CONFIG["enable_thinking"]  # ✅ ENABLE THINKING
        )
        
        inputs = self.tokenizer([text_input], return_tensors="pt").to(self.llm.device)
        input_length = inputs.input_ids.shape[1]
        
        tokenization_time = time.perf_counter() - tokenization_start
        
        # ==========================================
        # ✅ GENERATION (WITH THINKING TOKENS)
        # ==========================================
        generation_start = time.perf_counter()
        
        with torch.no_grad():
            generated_ids = self.llm.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=GENERATION_CONFIG["do_sample"],
                temperature=GENERATION_CONFIG["temperature"],
                top_p=GENERATION_CONFIG["top_p"],
                top_k=GENERATION_CONFIG["top_k"],
                min_p=GENERATION_CONFIG["min_p"],
                repetition_penalty=GENERATION_CONFIG["repetition_penalty"],
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        output_ids = generated_ids[0][input_length:].tolist()
        
        # ==========================================
        # ✅ PARSE THINKING TOKENS
        # ==========================================
        thinking_content, main_ids = parse_thinking_tokens(output_ids, self.tokenizer)
        
        # Decode main output
        sql_content = self.tokenizer.decode(main_ids, skip_special_tokens=True).strip()
        
        generation_time = time.perf_counter() - generation_start
        
        # ==========================================
        # ✅ CLEAN SQL
        # ==========================================
        sql = sql_content
        
        # Remove markdown
        sql = re.sub(r"^```sql\s*", "", sql, flags=re.IGNORECASE)
        sql = re.sub(r"^```\s*", "", sql)
        sql = re.sub(r"```$", "", sql).strip()
        
        # Remove thinking remnants
        sql = re.sub(r"<think>.*?</think>", "", sql, flags=re.DOTALL)
        
        # Ensure SELECT
        if not sql.lower().startswith(("select", "with")):
            idx_sel = sql.lower().find("select")
            if idx_sel != -1:
                sql = sql[idx_sel:]
            else:
                sql = "SELECT " + sql
        
        # Ensure semicolon
        if ";" in sql:
            sql = sql.split(";")[0] + ";"
        else:
            sql = sql.strip() + ";"
        
        final_sql = sqlite_sanity_fix(sql)
        
        return final_sql, generation_time, tokenization_time, thinking_content

    def run_generation(self, limit=None):
        """Run inference on all test queries"""
        start_total = time.perf_counter()
        
        with open(PATHS["test_data"]) as f:
            data = json.load(f)
        
        if limit:
            data = data[:limit]
            console.print(f"[yellow]Debug Mode: Processing first {limit} queries.[/yellow]")
        
        predictions, golds = {}, []
        console.print(f"Processing {len(data)} queries...\n")
        
        for idx, item in tqdm(enumerate(data), total=len(data)):
            query_start = time.perf_counter()
            
            db_id = item["db_id"]
            question = item["question"]
            evidence = item.get("evidence", "")
            difficulty = item.get("difficulty", "unknown")
            
            golds.append(f"{item['SQL']}\t{db_id}\n")
            
            # ✅ SCHEMA LOADING
            schema_start = time.perf_counter()
            db_path = os.path.join(PATHS["databases"], db_id, f"{db_id}.sqlite")
            schema = get_schema_with_samples(db_path, num_samples=NUM_SAMPLES)
            schema_loading_time = time.perf_counter() - schema_start
            
            # ✅ GENERATION
            predicted_sql, generation_time, tokenization_time, thinking_content = self.generate_sql(
                schema, evidence, question
            )
            
            query_total_time = time.perf_counter() - query_start
            
            # Save prediction
            predictions[str(idx)] = f"{predicted_sql}\t----- bird -----\t{db_id}"
            
            # ✅ TRACK PER-DIFFICULTY STATS
            self.stats["total_queries"] += 1
            self.stats["by_difficulty"][difficulty]["count"] += 1
            self.stats["by_difficulty"][difficulty]["total_time"] += query_total_time
            self.stats["by_difficulty"][difficulty]["generation_time"] += generation_time
            self.stats["by_difficulty"][difficulty]["tokenization_time"] += tokenization_time
            self.stats["by_difficulty"][difficulty]["schema_loading_time"] += schema_loading_time
            
            if self.debug:
                console.print(f"\n[cyan]Q{idx} ({difficulty}):[/cyan] {question}")
                
                # Show thinking if available
                if thinking_content:
                    console.print(f"[magenta]💭 Thinking:[/magenta]")
                    # Truncate long thinking for display
                    thinking_preview = thinking_content[:200] + "..." if len(thinking_content) > 200 else thinking_content
                    console.print(f"[magenta]{thinking_preview}[/magenta]")
                
                console.print(f"[green]SQL:[/green] {predicted_sql}")
                console.print(f"[yellow]Time Breakdown (s):[/yellow]")
                console.print(f"  [yellow]├─ Total: {query_total_time:.3f}[/yellow]")
                console.print(f"  [yellow]├─ Schema Loading: {schema_loading_time:.3f}[/yellow]")
                console.print(f"  [yellow]├─ Tokenization: {tokenization_time:.3f}[/yellow]")
                console.print(f"  [yellow]└─ Generation: {generation_time:.3f}[/yellow]")
                console.print("-" * 80)
        
        total_runtime = time.perf_counter() - start_total
        self.stats["total_runtime"] = total_runtime
        
        # Save outputs
        os.makedirs(os.path.dirname(PATHS["output_pred"]), exist_ok=True)
        with open(PATHS["output_pred"], "w") as f:
            json.dump(predictions, f, indent=2)
        with open(PATHS["output_gold"], "w") as f:
            f.writelines(golds)
        
        # ==========================================
        # ✅ GENERATE STATS REPORT
        # ==========================================
        self._write_stats_report()
        self._display_stats_table()
        
        console.print(f"\n[green]✅ Inference complete! Results saved to {PATHS['output_pred']}[/green]")

    def _write_stats_report(self):
        """Write detailed stats to file"""
        total_q = self.stats['total_queries']
        
        with open(PATHS["stats_file"], "w") as f:
            f.write("=" * 70 + "\n")
            f.write("QWEN 3-32B SQL GENERATION - BASELINE (NO RAG) + THINKING MODE\n")
            f.write("=" * 70 + "\n\n")
            
            f.write("CONFIGURATION:\n")
            f.write(f"  Model: {PATHS['llm_model']}\n")
            f.write(f"  Max Tokens: {MAX_NEW_TOKENS}\n")
            f.write(f"  Temperature: {GENERATION_CONFIG['temperature']}\n")
            f.write(f"  Top-P: {GENERATION_CONFIG['top_p']}\n")
            f.write(f"  Top-K: {GENERATION_CONFIG['top_k']}\n")
            f.write(f"  Repetition Penalty: {GENERATION_CONFIG['repetition_penalty']}\n\n")
            
            f.write("THINKING MODE:\n")
            f.write(f"  Enabled: {THINKING_CONFIG['enable_thinking']}\n")
            f.write(f"  Thinking Budget: {THINKING_CONFIG['thinking_budget']} tokens\n")
            f.write(f"  Max Thinking Length: {THINKING_CONFIG['max_thinking_length']} tokens\n\n")
            
            f.write(f"OVERALL STATISTICS:\n")
            f.write(f"  Total Queries: {total_q}\n")
            f.write(f"  Total Runtime: {self.stats['total_runtime']:.2f} seconds\n")
            f.write(f"  Avg Time per Query: {self.stats['total_runtime'] / max(1, total_q):.3f}s\n\n")
            
            f.write("-" * 70 + "\n")
            f.write("PER-DIFFICULTY BREAKDOWN:\n")
            f.write("-" * 70 + "\n\n")
            
            for difficulty in sorted(self.stats["by_difficulty"].keys()):
                stats = self.stats["by_difficulty"][difficulty]
                count = stats["count"]
                
                if count == 0:
                    continue
                
                f.write(f"[{difficulty.upper()}]\n")
                f.write(f"  Queries: {count}\n")
                f.write(f"  Avg Total Time: {stats['total_time'] / count:.3f}s\n")
                f.write(f"  Avg Schema Loading: {stats['schema_loading_time'] / count:.3f}s\n")
                f.write(f"  Avg Tokenization: {stats['tokenization_time'] / count:.3f}s\n")
                f.write(f"  Avg Generation: {stats['generation_time'] / count:.3f}s\n")
                f.write("\n")

    def _display_stats_table(self):
        """Display stats in rich table"""
        table = Table(title="Performance by Difficulty (Baseline - No RAG)")
        table.add_column("Difficulty", style="cyan")
        table.add_column("Count", justify="right", style="magenta")
        table.add_column("Avg Total (s)", justify="right", style="green")
        table.add_column("Schema (s)", justify="right", style="blue")
        table.add_column("Tokenize (s)", justify="right", style="yellow")
        table.add_column("Generate (s)", justify="right", style="red")
        
        for difficulty in sorted(self.stats["by_difficulty"].keys()):
            stats = self.stats["by_difficulty"][difficulty]
            count = stats["count"]
            
            if count == 0:
                continue
            
            table.add_row(
                difficulty,
                str(count),
                f"{stats['total_time'] / count:.3f}",
                f"{stats['schema_loading_time'] / count:.3f}",
                f"{stats['tokenization_time'] / count:.3f}",
                f"{stats['generation_time'] / count:.3f}"
            )
        
        console.print("\n")
        console.print(table)

# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Qwen 3-32B SQL Generation (Baseline - No RAG)"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Debug mode (5 queries + verbose output)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit number of queries to process"
    )
    args = parser.parse_args()
    
    limit_val = DEBUG_SIZE if args.debug else args.limit
    
    pipeline = QwenBaselineInference(debug=args.debug)
    pipeline.run_generation(limit=limit_val)