# src/infer/run.py
#
# Pipeline inferensi SHARE untuk evaluasi BIRD dev-set.
# Alur: RAG → Initial SQL (LLM) → BAM → SAM → LOM → Final SQL (LLM)
#
# Contoh eksekusi:
#   python -m src.infer.run \
#       --data_config_path  ../../../dataset/dev/data_config.json \
#       --bam_model_path    models/bam \
#       --sam_model_path    models/sam \
#       --lom_model_path    models/lom \
#       --input_sql_path    path/to/initial_sql.json \
#       --output_dir        eval-result/output \
#       --resume_from       bam
#       --debug             (opsional)

from src.utils import extract_schema, format_for_prompt, get_highlighted_schema
from src.prompts.for_infer import (
    initial_sql_prompt,
    ft_sr_to_sql,
    sql2sr_prompt,
    mask_schema_prompt,
    fill_in_schema_prompt,
    sr2sr_prompt,
)
from src.call_models.rag import RAGRetriever
from src.call_models.qwen import LocalModelInference
from src.call_models.share import BAM, SAM, LOM
from rich.panel import Panel
from rich.console import Console
from tqdm import tqdm
import os
import json
import re
import time
import logging
import argparse
import warnings

warnings.filterwarnings("ignore")

console = Console()
logger = logging.getLogger(__name__)

# ============================================================
# KONFIGURASI GPU
# ============================================================
LLM_DEVICE = "cuda:0"   # Qwen3-32B
SLM_DEVICE = "cuda:0"   # BAM / SAM / LOM

VERBOSE = False


def log(msg: str):
    if VERBOSE:
        console.print(msg)


# ============================================================
# PATH SETUP  (disesuaikan dengan struktur folder project)
# ============================================================
CHATBOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
ROOT_DIR = os.path.dirname(os.path.dirname(CHATBOT_DIR))

BAM_MODEL_PATH = os.path.join(CHATBOT_DIR, "models/bam")
SAM_MODEL_PATH = os.path.join(CHATBOT_DIR, "models/sam")
LOM_MODEL_PATH = os.path.join(CHATBOT_DIR, "models/lom")
GEN_MODEL_PATH = os.path.join(ROOT_DIR,    "../models/Qwen3-32B")


# ============================================================
# UTILITAS DATABASE & SQL
# ============================================================
def load_schema_from_db(db_path: str) -> tuple:
    """
    Baca skema dari file SQLite menggunakan utils.py.
    Return:
        flat_schema : list[str]  — ["table.column", ...]
        fk_dict     : dict       — {"table.col": "ref_table.ref_col", ...}
        schema_dict : dict       — hasil mentah extract_schema(), dipakai untuk
                                   get_highlighted_schema() di pipeline
    """
    if not os.path.exists(db_path):
        logger.warning(f"Database tidak ditemukan: {db_path}")
        return [], {}, {}

    schema_dict, fk_relations = extract_schema(db_path)
    flat_schema, _, fk_dict = format_for_prompt(schema_dict, fk_relations)
    #                          ↑ column_desc diabaikan (tidak dipakai di pipeline ini)
    return flat_schema, fk_dict, schema_dict


def sqlite_sanity_fix(sql: str) -> str:
    """Normalisasi SQL agar kompatibel dengan SQLite."""
    sql = sql.replace("\n", " ")
    sql = re.sub(r'\bILIKE\b',           'LIKE',      sql, flags=re.IGNORECASE)
    sql = re.sub(r'FULL\s+OUTER\s+JOIN', 'LEFT JOIN', sql, flags=re.IGNORECASE)
    sql = re.sub(r'RIGHT\s+JOIN',        'LEFT JOIN', sql, flags=re.IGNORECASE)
    return " ".join(sql.split())


def clean_sql(raw: str) -> str:
    """
    Bersihkan output mentah LLM menjadi SQL yang valid.
    generate_data() sudah memisahkan content dari <think>...</think>,
    jadi di sini cukup tangani markdown code-block dan normalisasi akhir.
    """
    # Hapus markdown code-block (```sql, ```sqlite, ```)
    sql = re.sub(r"^```(?:sql|sqlite)?\s*", "",
                 raw.strip(), flags=re.IGNORECASE)
    sql = re.sub(r"```$", "", sql).strip()

    # Pastikan diawali SELECT / WITH
    if not any(sql.lower().startswith(x) for x in ["select", "with"]):
        idx = sql.lower().find("select")
        sql = sql[idx:] if idx != -1 else "SELECT " + sql.lstrip()

    # Titik-koma tunggal di akhir
    sql = sql.strip()
    sql = (sql.split(";")[0] + ";") if ";" in sql else sql + ";"

    return sqlite_sanity_fix(sql)


# ============================================================
# INISIALISASI SISTEM
# ============================================================
def initialize_system(
    bam_path: str = BAM_MODEL_PATH,
    sam_path: str = SAM_MODEL_PATH,
    lom_path: str = LOM_MODEL_PATH,
    gen_path: str = GEN_MODEL_PATH,
) -> dict:
    """
    Muat semua model ke GPU masing-masing.
    BAM/SAM/LOM → SLM_DEVICE
    Generator    → LLM_DEVICE (via device_map="auto" di LocalModelInference)
    RAGRetriever → CPU (embedding)
    """
    log("Initializing system...")
    try:
        # LLM generator (device_map="auto" sudah dihandle di dalam LocalModelInference)
        console.print(f"[bold blue]Memuat Generator (LLM)...[/bold blue]")
        generator = LocalModelInference(
            gen_path, device=LLM_DEVICE, verbose=True)

        # SLM — signature: (model_path, base_model_path=None, device="cuda")
        console.print(f"[bold blue]Memuat BAM...[/bold blue]")
        bam = BAM(model_path=bam_path, device=SLM_DEVICE)

        console.print(f"[bold blue]Memuat SAM...[/bold blue]")
        sam = SAM(model_path=sam_path, device=SLM_DEVICE)

        console.print(f"[bold blue]Memuat LOM...[/bold blue]")
        lom = LOM(model_path=lom_path, device=SLM_DEVICE)

        # RAG (selalu aktif, berjalan di CPU)
        console.print(f"[bold blue]Memuat RAG Retriever...[/bold blue]")
        retriever = RAGRetriever()

        models = {
            "generator": generator,
            "bam":       bam,
            "sam":       sam,
            "lom":       lom,
            "retriever": retriever,
        }
        console.print("[bold green]✅ Semua model siap.[/bold green]\n")
        return models

    except Exception as e:
        logger.exception("Inisialisasi gagal")
        raise RuntimeError(f"Gagal memuat sistem: {e}")


# ============================================================
# PIPELINE PER SATU ITEM
# ============================================================
def process_single(
    question:    str,
    evidence:    str,
    flat_schema: list,
    fk_dict:     dict,
    schema_dict: dict,
    models:      dict,
    debug:       bool = False,
) -> str:
    """
    Jalankan pipeline 5-fase untuk satu pertanyaan:
      Phase 0 – RAG retrieval
      Phase 1 – Initial SQL         (LLM / generator)
      Phase 2 – sql2traj_single     (BAM)
      Phase 3 – mask_traj_single    (BAM) → schema_augment_single (SAM)
      Phase 4 – modify_traj_single  (LOM)
      Phase 5 – Final SQL           (LLM / generator)

    flat_schema : list[str]  dari utils.format_for_prompt  → ["table.col", ...]
    fk_dict     : dict       dari utils.format_for_prompt  → {"t.col": "ref.col"}
    schema_dict : dict       dari utils.extract_schema()   → dipakai get_highlighted_schema

    Return: SQL string bersih
    """
    # schema_context (full) dikirim ke semua SLM sebagai string
    schema_context = "\n".join(flat_schema)

    # ── Phase 0: RAG ─────────────────────────────────────────
    # retrieve_examples(question) → (str, list[float])
    rag_examples, _ = models['retriever'].retrieve_examples(question)
    rag_block = f"\n[REFERENCE EXAMPLES]\n{rag_examples}\n" if rag_examples else ""

    # ── Phase 1: Initial SQL ──────────────────────────────────
    init_prompt = initial_sql_prompt.format(
        schema=schema_context,
        rag_block=rag_block,
        question=question,
        evidence=evidence,
    )

    if debug:
        console.print(Panel(
            init_prompt,
            title="[bold white on dark_blue] PROMPT → LLM: Initial SQL [/bold white on dark_blue]",
            border_style="bright_black",
        ))

    # generate_data → (reasoning, content, token_usage)
    _, initial_sql_raw, _ = models['generator'].generate_data(init_prompt)
    initial_sql = clean_sql(initial_sql_raw)

    if debug:
        console.print(Panel(
            f"[bold]Initial SQL:[/bold]\n{initial_sql}",
            title="[yellow]Phase 1 – Initial SQL[/yellow]", border_style="yellow"
        ))

    # ── Highlighted Schema (dari initial SQL) ─────────────────
    # Ambil hanya tabel+kolom yang benar-benar muncul di initial_sql
    highlighted_list = get_highlighted_schema(schema_dict, initial_sql)
    highlighted_schema = "\n".join(highlighted_list)

    if debug:
        console.print(Panel(
            highlighted_schema or "(kosong — fallback ke full schema)",
            title="[yellow]Highlighted Schema[/yellow]", border_style="yellow"
        ))

    # ── Phase 2: BAM – sql2traj ───────────────────────────────
    if debug:
        _bam_sql2traj_prompt = sql2sr_prompt.format(
            schema=schema_context,
            sql=initial_sql,
        )
        console.print(Panel(
            _bam_sql2traj_prompt,
            title="[bold white on purple] PROMPT → BAM: sql2traj [/bold white on purple]",
            border_style="magenta",
        ))

    sr_initial = models['bam'].sql2traj_single(
        sql=initial_sql,
        schema_info=schema_context
    )["response"]

    if debug:
        console.print(Panel(
            sr_initial,
            title="[bold magenta]Phase 2 – BAM: sql2traj → RESPONSE[/bold magenta]",
            border_style="magenta",
        ))

    # ── Phase 3a: BAM – mask_traj ────────────────────────────
    if debug:
        _sr_initial_content = models['bam'].re_keywords(
            sr_initial, "SR") if "```SR" in sr_initial else sr_initial
        _bam_mask_prompt = mask_schema_prompt.format(sr=_sr_initial_content)
        console.print(Panel(
            _bam_mask_prompt,
            title="[bold white on purple] PROMPT → BAM: mask_traj [/bold white on purple]",
            border_style="magenta",
        ))

    sr_masked = models['bam'].mask_traj_single(
        sr_text=sr_initial
    )["response"]

    if debug:
        console.print(Panel(
            sr_masked,
            title="[bold magenta]Phase 3a – BAM: mask_traj → RESPONSE[/bold magenta]",
            border_style="magenta",
        ))

    # ── Phase 3b: SAM – schema_augment ───────────────────────
    if debug:
        _masked_content = models['sam'].re_keywords(
            sr_masked, "SR") if "```SR" in sr_masked else sr_masked
        _sam_prompt = fill_in_schema_prompt.format(
            schema=schema_context,
            highlighted_schema=highlighted_schema,
            question=question,
            evidence=evidence,
            masked_sr=_masked_content,
        )
        console.print(Panel(
            _sam_prompt,
            title="[bold white on blue] PROMPT → SAM: schema_augment [/bold white on blue]",
            border_style="blue",
        ))

    sr_augmented = models['sam'].schema_augment_single(
        full_schema=schema_context,
        highlighted_schema=highlighted_schema,   # ← hasil get_highlighted_schema
        question=question,
        evidence=evidence,
        masked_sr=sr_masked
    )["response"]

    if debug:
        console.print(Panel(
            sr_augmented,
            title="[bold blue]Phase 3b – SAM: schema_augment → RESPONSE[/bold blue]",
            border_style="blue",
        ))

    # ── Phase 4: LOM – modify_traj ───────────────────────────
    if debug:
        _sr_augmented_content = models['lom'].re_keywords(
            sr_augmented, "SR") if "```SR" in sr_augmented else sr_augmented
        _lom_prompt = sr2sr_prompt.format(
            schema=schema_context,
            question=question,
            evidence=evidence,
            sr=_sr_augmented_content,
        )
        console.print(Panel(
            _lom_prompt,
            title="[bold white on green] PROMPT → LOM: modify_traj [/bold white on green]",
            border_style="green",
        ))

    final_reasoning = models['lom'].modify_traj_single(
        schema_text=schema_context,
        question=question,
        evidence=evidence,
        sr_text=sr_augmented
    )["response"]

    if debug:
        console.print(Panel(
            final_reasoning,
            title="[bold green]Phase 4 – LOM: modify_traj → RESPONSE[/bold green]",
            border_style="green",
        ))

    # ── Phase 5: Final SQL ────────────────────────────────────
    # fk_dict yang akurat dari utils dipakai di sini
    final_prompt = ft_sr_to_sql.format(
        schema=schema_context,
        fk_dic=fk_dict,
        question=question,
        evidence=evidence,
        sr=final_reasoning,
    )

    if debug:
        console.print(Panel(
            final_prompt,
            title="[bold white on dark_blue] PROMPT → LLM: Final SQL [/bold white on dark_blue]",
            border_style="bright_black",
        ))

    _, final_sql_raw, _ = models['generator'].generate_data(final_prompt)
    final_sql = clean_sql(final_sql_raw)

    return final_sql


# ============================================================
# BIRD EVALUATION RUNNER
# ============================================================
def run_bird_evaluation(
    models:      dict,
    data_config: dict,
    output_dir:  str,
    debug:       bool = False,
    limit:       int = None,
):
    """
    Iterasi seluruh BIRD dev-set, jalankan pipeline per item, simpan:
      - final_sql.json  → format BIRD evaluation tool
      - gold.sql        → referensi SQL + db_id
      - metrics.json    → ringkasan waktu per fase
    """
    os.makedirs(output_dir, exist_ok=True)

    # Baca dataset dari data_config
    dev_data_path = data_config["dev_data"]
    db_dir = data_config["dev_db_dir"]

    if not os.path.exists(dev_data_path):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dev_data_path}")

    with open(dev_data_path) as f:
        data = json.load(f)

    if limit:
        data = data[:limit]
        console.print(
            f"[yellow]⚠  Debug mode: hanya memproses {limit} query.[/yellow]")

    console.print(
        f"[bold]Memproses {len(data)} query dari BIRD dev-set...[/bold]\n")

    predictions: dict = {}
    gold_lines:  list = []
    errors:      int = 0
    start_total = time.perf_counter()

    for idx, item in tqdm(enumerate(data), total=len(data), desc="Inference"):
        db_id = item["db_id"]
        question = item["question"]
        evidence = item.get("evidence", "")
        gold_sql = item.get("SQL", "")

        gold_lines.append(f"{gold_sql}\t{db_id}\n")

        # Ambil skema via utils.py → flat_schema (list) + fk_dict (dict) + schema_dict (raw)
        db_path = os.path.join(db_dir, db_id, f"{db_id}.sqlite")
        flat_schema, fk_dict, schema_dict = load_schema_from_db(db_path)

        # Jalankan pipeline
        try:
            pred_sql = process_single(
                question=question,
                evidence=evidence,
                flat_schema=flat_schema,
                fk_dict=fk_dict,
                schema_dict=schema_dict,
                models=models,
                debug=debug,
            )
        except Exception as e:
            logger.error(f"[idx={idx}] Pipeline error: {e}")
            pred_sql = "SELECT 1;"
            errors += 1

        predictions[str(idx)] = f"{pred_sql}\t----- bird -----\t{db_id}"

        if debug:
            console.print(Panel(
                f"[bold]Q:[/bold]    {question}\n"
                f"[bold]Gold:[/bold]  {gold_sql}\n"
                f"[bold]Pred:[/bold]  {pred_sql}",
                title=f"[cyan]Item {idx} | {db_id}[/cyan]",
                border_style="cyan",
            ))

    total_runtime = time.perf_counter() - start_total
    n = max(1, len(data))

    # Simpan output
    pred_path = os.path.join(output_dir, "final_sql.json")
    gold_path = os.path.join(output_dir, "gold.sql")
    metrics_path = os.path.join(output_dir, "metrics.json")

    with open(pred_path, "w") as f:
        json.dump(predictions, f, indent=2)

    with open(gold_path, "w") as f:
        f.writelines(gold_lines)

    metrics = {
        "total_queries":        len(data),
        "errors":               errors,
        "total_runtime_s":      round(total_runtime, 2),
        "avg_per_query_s":      round(total_runtime / n, 3),
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    console.print(f"\n[bold green]✅ Evaluasi selesai![/bold green]")
    console.print(f"  Final SQL → {pred_path}")
    console.print(f"  Gold SQL  → {gold_path}")
    console.print(f"  Metrics   → {metrics_path}")
    console.print(
        f"  Runtime   : {total_runtime:.2f} s  |  "
        f"avg/query: {total_runtime/n:.2f} s  |  "
        f"errors: {errors}"
    )


# ============================================================
# ARGUMENT PARSER
# ============================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="Inferensi SHARE pipeline untuk evaluasi BIRD dev-set."
    )
    parser.add_argument(
        "--data_config_path", type=str, required=True,
        help=(
            "Path ke data_config.json. File ini harus berisi:\n"
            '  "dev_data"    : path ke dev.json\n'
            '  "dev_db_dir"  : path ke folder dev_databases\n'
        ),
    )
    parser.add_argument(
        "--bam_model_path", type=str, default=BAM_MODEL_PATH,
        help="Path ke checkpoint model BAM (default: CHATBOT_DIR/models/bam)."
    )
    parser.add_argument(
        "--sam_model_path", type=str, default=SAM_MODEL_PATH,
        help="Path ke checkpoint model SAM (default: CHATBOT_DIR/models/sam)."
    )
    parser.add_argument(
        "--lom_model_path", type=str, default=LOM_MODEL_PATH,
        help="Path ke checkpoint model LOM (default: CHATBOT_DIR/models/lom)."
    )
    parser.add_argument(
        "--gen_model_path", type=str, default=GEN_MODEL_PATH,
        help="Path ke LLM generator (default: ROOT_DIR/models/Qwen3-32B)."
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Direktori untuk menyimpan final_sql.json, gold.sql, metrics.json."
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Cetak detail output setiap query."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Batasi jumlah query yang diproses (default: semua)."
    )
    parser.add_argument(
        "--verbose", action="store_true",
        help="Log verbose saat inisialisasi model."
    )
    return parser.parse_args()


# ============================================================
# ENTRY POINT
# ============================================================
if __name__ == "__main__":
    opt = parse_args()

    if opt.verbose:
        VERBOSE = True

    # Baca data_config.json
    data_config_path = os.path.abspath(opt.data_config_path)
    if not os.path.exists(data_config_path):
        raise FileNotFoundError(
            f"data_config.json tidak ditemukan: {data_config_path}")
    with open(data_config_path) as f:
        data_config = json.load(f)

    # Pastikan key wajib ada
    for key in ["dev_data", "dev_db_dir"]:
        if key not in data_config:
            raise KeyError(
                f"Key '{key}' tidak ditemukan di data_config.json.\n"
                f"Key yang tersedia: {list(data_config.keys())}"
            )

    console.print("\n[bold]=========== PATH CHECK ===========[/bold]")
    console.print(f"  data_config  : {data_config_path}")
    console.print(f"  dev_data     : {data_config['dev_data']}")
    console.print(f"  dev_db_dir   : {data_config['dev_db_dir']}")
    console.print(f"  bam          : {opt.bam_model_path}")
    console.print(f"  sam          : {opt.sam_model_path}")
    console.print(f"  lom          : {opt.lom_model_path}")
    console.print(f"  generator    : {opt.gen_model_path}")
    console.print(f"  output_dir   : {opt.output_dir}")
    console.print(f"  debug        : {opt.debug}")
    console.print(f"  limit        : {opt.limit or 'semua'}")
    console.print("[bold]==================================[/bold]\n")

    # Tentukan limit
    limit_val = opt.limit if opt.limit else (5 if opt.debug else None)

    # Inisialisasi semua model
    models = initialize_system(
        bam_path=os.path.abspath(opt.bam_model_path),
        sam_path=os.path.abspath(opt.sam_model_path),
        lom_path=os.path.abspath(opt.lom_model_path),
        gen_path=os.path.abspath(opt.gen_model_path),
    )

    # Jalankan evaluasi
    run_bird_evaluation(
        models=models,
        data_config=data_config,
        output_dir=os.path.abspath(opt.output_dir),
        debug=opt.debug,
        limit=limit_val,
    )
