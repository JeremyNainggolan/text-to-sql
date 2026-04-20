# ==============================================================================
# IMPROVED RAG PIPELINE - Baseline Style + Difficulty Tracking
# Schema with Samples + Structured Prompt + Per-Difficulty Latency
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

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
warnings.filterwarnings("ignore")

import chromadb
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console()

# ==========================================
# CONFIG
# ==========================================
PATHS = {
    "test_data":    "../../../dataset/dev/dev.json",
    "databases":    "../../../dataset/dev/dev_databases",
    "vector_db":    "../kb/tasi113_kb",
    "embed_model":  "../../../models/Qwen3-Embedding-0.6B",
    "llm_model":    "../../../models/Qwen3-32B",
    "output_pred":      "../eval-result/tasi113_semhas_a2_pred.json",
    "output_gold":      "../eval-result/tasi113_semhas_a2_gold.sql",
    "output_retrieval": "../eval-result/tasi113_semhas_a2_retrieval.txt",
    "stats_file":       "../eval-result/tasi113_semhas_a2_stats.txt"
}

TOP_K_RETRIEVAL = 5
SIMILARITY_THRESHOLD = 0.4
MAX_NEW_TOKENS = 8192
NUM_SAMPLES = 1

# ==========================================
# UTILS
# ==========================================

def sqlite_sanity_fix(sql):
    sql = sql.replace("\n", " ")
    sql = re.sub(r'\bILIKE\b', 'LIKE', sql, flags=re.IGNORECASE)
    sql = re.sub(r'FULL\s+OUTER\s+JOIN', 'LEFT JOIN', sql, flags=re.IGNORECASE)
    sql = re.sub(r'RIGHT\s+JOIN', 'LEFT JOIN', sql, flags=re.IGNORECASE)
    return " ".join(sql.split())

def get_schema_with_samples(db_path, num_samples=3):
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
# RAG CLASS
# ==========================================

class ImprovedRAGPipeline:
    def __init__(self, debug=False):
        self.debug = debug
        console.print(f"[bold blue]Initializing Improved RAG Pipeline (Thinking Mode + Difficulty Tracking)[/bold blue]")
        
        # Load retriever
        self.retriever = SentenceTransformer(PATHS["embed_model"], trust_remote_code=True)
        self.db_client = chromadb.PersistentClient(path=PATHS["vector_db"])
        self.collection = self.db_client.get_collection(name="text2sql_knowledge_base")
        
        # Load LLM
        self.tokenizer = AutoTokenizer.from_pretrained(PATHS["llm_model"], trust_remote_code=True)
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
            "total_retrieved_docs": 0,
            "total_runtime": 0,
            "by_difficulty": defaultdict(lambda: {
                "count": 0,
                "total_time": 0,
                "retrieval_time": 0,
                "generation_time": 0
            })
        }

    def retrieve_examples(self, question, evidence):
        """RAG retrieval — returns (examples_str, retrieval_query, retrieved_items)"""
        query = f"{question} {evidence}"
        query_vector = self.retriever.encode([query], normalize_embeddings=True).tolist()
        
        results = self.collection.query(
            query_embeddings=query_vector,
            n_results=TOP_K_RETRIEVAL * 3,
            include=["metadatas", "distances"]
        )
        
        retrieved, seen, retrieved_items = [], set(), []
        if results["metadatas"]:
            for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
                similarity = 1 - dist
                if similarity < SIMILARITY_THRESHOLD:
                    continue
                
                sid = meta.get("source_id", "")
                if sid in seen:
                    continue
                seen.add(sid)
                
                if meta.get("question") and meta.get("sql"):
                    retrieved.append(
                        f"-- Example Question: {meta['question']}\n"
                        f"-- Example SQL: {meta['sql']}"
                    )
                    retrieved_items.append({
                        "question": meta["question"],
                        "sql": meta["sql"]
                    })
                
                if len(retrieved) >= TOP_K_RETRIEVAL:
                    break
        
        examples_str = "\n\n".join(retrieved) if retrieved else "(No similar examples found)"
        return examples_str, query, retrieved_items

    def generate_sql(self, schema, evidence, question, examples):
        """Generate SQL with baseline-style prompt"""
        
        # ==========================================
        # ✅ BASELINE-STYLE STRUCTURED PROMPT
        # ==========================================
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
                    "4. Learn from the reference examples but adapt to the current question.\n"
                    "5. Do not hallucinate tables or columns.\n"
                    "6. Output ONLY the final SQL query inside a single code block.\n"
                    "7. Do NOT include explanations, comments, or reasoning in the output.\n"
                )
            },
            {
                "role": "user",
                "content": (
                    "### DATABASE SCHEMA (with sample data):\n"
                    f"{schema}\n\n"
                    
                    "### REFERENCE EXAMPLES (from similar queries):\n"
                    f"{examples}\n\n"
                    
                    "### EVIDENCE:\n"
                    f"{evidence}\n\n"
                    
                    "### QUESTION:\n"
                    f"{question}\n"
                )
            }
        ]
        
        text_input = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True
        )
        
        inputs = self.tokenizer([text_input], return_tensors="pt").to(self.llm.device)
        input_length = inputs.input_ids.shape[1]
        
        with torch.no_grad():
            generated_ids = self.llm.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.6,
                top_p=0.95,
                top_k=20,
                min_p=0,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id
            )
        
        output_ids = generated_ids[0][input_length:].tolist()
        
        # ==========================================
        # ✅ PARSE THINKING (Token 151668 = </think>)
        # ==========================================
        thinking_content = ""
        sql_content = ""
        
        try:
            if 151668 in output_ids:
                idx_split = output_ids.index(151668)
                thinking_ids = output_ids[:idx_split]
                sql_ids = output_ids[idx_split + 1:]
                
                thinking_content = self.tokenizer.decode(thinking_ids, skip_special_tokens=True).strip()
                sql_content = self.tokenizer.decode(sql_ids, skip_special_tokens=True).strip()
            else:
                sql_content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        except:
            sql_content = self.tokenizer.decode(output_ids, skip_special_tokens=True).strip()
        
        # Debug output
        if self.debug and thinking_content:
            console.print(Panel(thinking_content, title="[bold yellow]Thinking Process[/bold yellow]", border_style="yellow"))
        
        # ==========================================
        # ✅ CLEAN SQL OUTPUT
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
        
        return sqlite_sanity_fix(sql)

    def run_generation(self, limit=None):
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
            difficulty = item.get("difficulty", "unknown")  # ✅ Get difficulty
            
            golds.append(f"{item['SQL']}\t{db_id}\n")
            
            # Retrieval
            retrieval_start = time.perf_counter()
            examples, retrieval_query, retrieved_items = self.retrieve_examples(question, evidence)
            retrieval_time = time.perf_counter() - retrieval_start
            
            # Schema
            db_path = os.path.join(PATHS["databases"], db_id, f"{db_id}.sqlite")
            schema = get_schema_with_samples(db_path, num_samples=NUM_SAMPLES)
            
            # Generation
            generation_start = time.perf_counter()
            predicted_sql = self.generate_sql(schema, evidence, question, examples)
            generation_time = time.perf_counter() - generation_start
            
            query_total_time = time.perf_counter() - query_start
            
            # Save prediction
            predictions[str(idx)] = f"{predicted_sql}\t----- bird -----\t{db_id}"
            
            # ✅ TRACK PER-DIFFICULTY STATS
            self.stats["total_queries"] += 1
            self.stats["total_retrieved_docs"] += len(retrieved_items)
            self.stats["by_difficulty"][difficulty]["count"] += 1
            self.stats["by_difficulty"][difficulty]["total_time"] += query_total_time
            self.stats["by_difficulty"][difficulty]["retrieval_time"] += retrieval_time
            self.stats["by_difficulty"][difficulty]["generation_time"] += generation_time
            
            # ✅ WRITE RETRIEVAL DETAILS
            self._append_retrieval_record(idx, question, retrieval_query, retrieved_items)
            
            if self.debug:
                console.print(f"\n[cyan]Q{idx} ({difficulty}):[/cyan] {question}")
                console.print(f"[green]SQL:[/green] {predicted_sql}")
                console.print(f"[yellow]Time: {query_total_time:.2f}s (R: {retrieval_time:.2f}s, G: {generation_time:.2f}s)[/yellow]")
                console.print("-" * 80)
        
        total_runtime = time.perf_counter() - start_total
        self.stats["total_runtime"] = total_runtime
        
        # Save outputs
        os.makedirs(os.path.dirname(PATHS["output_pred"]), exist_ok=True)
        with open(PATHS["output_pred"], "w") as f:
            json.dump(predictions, f, indent=2)
        with open(PATHS["output_gold"], "w") as f:
            f.writelines(golds)
        
        console.print(f"[green]✅ Retrieval log saved to {PATHS['output_retrieval']}[/green]")
        
        # ==========================================
        # ✅ GENERATE STATS REPORT
        # ==========================================
        self._write_stats_report()
        self._display_stats_table()
        
        console.print(f"\n[green]✅ Inference complete! Results saved to {PATHS['output_pred']}[/green]")

    def _append_retrieval_record(self, idx, question, retrieval_query, retrieved_items):
        """Append one query's retrieval details to the retrieval output file"""
        mode = "w" if idx == 0 else "a"
        with open(PATHS["output_retrieval"], mode, encoding="utf-8") as f:
            if idx == 0:
                f.write("=" * 60 + "\n")
                f.write("RETRIEVAL LOG\n")
                f.write("=" * 60 + "\n\n")
            
            f.write(f"[Query {idx}]\n")
            f.write(f"question: {question}\n")
            f.write(f"retrieval question: {retrieval_query}\n")
            
            if retrieved_items:
                for i, item in enumerate(retrieved_items, 1):
                    f.write(f"retrieval SQL [{i}]: {item['sql']}\n")
            else:
                f.write("retrieval SQL: (No similar examples found)\n")
            
            f.write("\n")

    def _write_stats_report(self):
        """Write detailed stats to file"""
        total_q = self.stats['total_queries']
        total_ret = self.stats['total_retrieved_docs']
        
        with open(PATHS["stats_file"], "w") as f:
            f.write("=" * 60 + "\n")
            f.write("IMPROVED RAG PIPELINE - PERFORMANCE REPORT\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Total Queries: {total_q}\n")
            f.write(f"Total Retrieved Documents: {total_ret}\n")
            f.write(f"Avg Retrieved Docs per Query: {total_ret / max(1, total_q):.2f}\n")
            f.write(f"Total Runtime: {self.stats['total_runtime']:.2f} seconds\n")
            f.write(f"Avg Time per Query: {self.stats['total_runtime'] / max(1, total_q):.3f}s\n\n")
            
            f.write("-" * 60 + "\n")
            f.write("PER-DIFFICULTY BREAKDOWN:\n")
            f.write("-" * 60 + "\n\n")
            
            for difficulty in sorted(self.stats["by_difficulty"].keys()):
                stats = self.stats["by_difficulty"][difficulty]
                count = stats["count"]
                
                if count == 0:
                    continue
                
                f.write(f"[{difficulty.upper()}]\n")
                f.write(f"  Queries: {count}\n")
                f.write(f"  Avg Total Time: {stats['total_time'] / count:.3f}s\n")
                f.write(f"  Avg Retrieval Time: {stats['retrieval_time'] / count:.3f}s\n")
                f.write(f"  Avg Generation Time: {stats['generation_time'] / count:.3f}s\n")
                f.write("\n")

    def _display_stats_table(self):
        """Display stats in rich table"""
        table = Table(title="Performance by Difficulty")
        table.add_column("Difficulty", style="cyan")
        table.add_column("Count", justify="right", style="magenta")
        table.add_column("Avg Total (s)", justify="right", style="green")
        table.add_column("Avg Retrieval (s)", justify="right", style="yellow")
        table.add_column("Avg Generation (s)", justify="right", style="blue")
        
        for difficulty in sorted(self.stats["by_difficulty"].keys()):
            stats = self.stats["by_difficulty"][difficulty]
            count = stats["count"]
            
            if count == 0:
                continue
            
            table.add_row(
                difficulty,
                str(count),
                f"{stats['total_time'] / count:.3f}",
                f"{stats['retrieval_time'] / count:.3f}",
                f"{stats['generation_time'] / count:.3f}"
            )
        
        console.print("\n")
        console.print(table)

# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--debug", action="store_true", help="Debug mode (5 queries + verbose output)")
    args = parser.parse_args()
    
    pipeline = ImprovedRAGPipeline(debug=args.debug)
    limit_val = 5 if args.debug else None
    pipeline.run_generation(limit=limit_val)