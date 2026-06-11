# src/infer/run.py

from src.utils import extract_schema, format_for_prompt, get_highlighted_schema, PhaseTimer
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
LLM_DEVICE = "cuda:1"   # Qwen3-32B
SLM_DEVICE = "cuda:1"   # BAM / SAM / LOM
VERBOSE = False


def log(msg: str):
    if VERBOSE:
        console.print(msg)


# ============================================================
# PATH SETUP
# ============================================================
CHATBOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
ROOT_DIR    = os.path.dirname(os.path.dirname(CHATBOT_DIR))
BAM_MODEL_PATH = os.path.join(CHATBOT_DIR, "models/bam")
SAM_MODEL_PATH = os.path.join(CHATBOT_DIR, "models/sam")
LOM_MODEL_PATH = os.path.join(CHATBOT_DIR, "models/lom")
GEN_MODEL_PATH = os.path.join(ROOT_DIR,    "../models/Qwen3-32B")

# Urutan fase yang valid untuk resume
PHASE_ORDER = ["phase1", "phase2", "phase3a", "phase3b", "phase4", "phase5"]


# ============================================================
# UTILITAS DATABASE & SQL
# ============================================================
def load_schema_from_db(db_path: str) -> tuple:
    """
    Baca skema dari file SQLite menggunakan utils.py.
    Return:
        flat_schema : list[str]  — ["table.column", ...]
        fk_dict     : dict       — {"table.col": "ref_table.ref_col", ...}
        schema_dict : dict       — hasil mentah extract_schema()
    """
    if not os.path.exists(db_path):
        logger.warning(f"Database tidak ditemukan: {db_path}")
        return [], {}, {}
    schema_dict, fk_relations = extract_schema(db_path)
    flat_schema, _, fk_dict = format_for_prompt(schema_dict, fk_relations)
    return flat_schema, fk_dict, schema_dict


def sqlite_sanity_fix(sql: str) -> str:
    """Normalisasi SQL agar kompatibel dengan SQLite."""
    sql = sql.replace("\n", " ")
    sql = re.sub(r'\bILIKE\b',           'LIKE',      sql, flags=re.IGNORECASE)
    sql = re.sub(r'FULL\s+OUTER\s+JOIN', 'LEFT JOIN', sql, flags=re.IGNORECASE)
    sql = re.sub(r'RIGHT\s+JOIN',        'LEFT JOIN', sql, flags=re.IGNORECASE)
    return " ".join(sql.split())


def clean_sql(raw: str) -> str:
    """Bersihkan output mentah LLM menjadi SQL yang valid."""
    sql = re.sub(r"^```(?:sql|sqlite)?\s*", "", raw.strip(), flags=re.IGNORECASE)
    sql = re.sub(r"```$", "", sql).strip()
    if not any(sql.lower().startswith(x) for x in ["select", "with"]):
        idx = sql.lower().find("select")
        sql = sql[idx:] if idx != -1 else "SELECT " + sql.lstrip()
    sql = sql.strip()
    sql = (sql.split(";")[0] + ";") if ";" in sql else sql + ";"
    return sqlite_sanity_fix(sql)


# ============================================================
# UTILITAS CHECKPOINT
# ============================================================
def get_ckpt_dir(output_dir: str) -> str:
    return os.path.join(output_dir, "checkpoint")


def save_checkpoint(output_dir: str, phase: str, items: list, latencies: dict, errors: int):
    ckpt_dir = get_ckpt_dir(output_dir)
    os.makedirs(ckpt_dir, exist_ok=True)

    # Field yang disimpan per item (schema_dict & flat_schema dikecualikan)
    SERIALIZABLE_KEYS = [
        "idx", "db_id", "question", "evidence", "gold_sql",
        "fk_dict", "schema_context",
        # hasil intermediate — hanya key yang sudah ada di item
        "initial_sql", "highlighted_schema",
        "sr_initial", "sr_masked", "sr_augmented",
        "final_reasoning",
    ]
    slim_items = []
    for item in items:
        slim = {k: item[k] for k in SERIALIZABLE_KEYS if k in item}
        slim_items.append(slim)

    ckpt_path     = os.path.join(ckpt_dir, f"{phase}_done.json")
    latency_path  = os.path.join(ckpt_dir, "latency_ckpt.json")
    progress_path = os.path.join(ckpt_dir, "progress.json")

    with open(ckpt_path, "w") as f:
        json.dump(slim_items, f)           # tidak indent agar lebih kecil
    with open(latency_path, "w") as f:
        json.dump(latencies, f)
    with open(progress_path, "w") as f:
        json.dump({"last_completed_phase": phase, "errors_so_far": errors}, f, indent=2)

    console.print(f"[dim]  💾 Checkpoint disimpan: {ckpt_path}[/dim]")


def load_checkpoint(output_dir: str) -> tuple:
    ckpt_dir      = get_ckpt_dir(output_dir)
    progress_path = os.path.join(ckpt_dir, "progress.json")
    latency_path  = os.path.join(ckpt_dir, "latency_ckpt.json")

    if not os.path.exists(progress_path):
        raise FileNotFoundError(
            f"Tidak ada checkpoint di {ckpt_dir}. Jalankan tanpa --resume untuk mulai baru.")

    with open(progress_path) as f:
        progress = json.load(f)

    last_phase = progress["last_completed_phase"]
    errors     = progress.get("errors_so_far", 0)

    ckpt_path = os.path.join(ckpt_dir, f"{last_phase}_done.json")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"progress.json menunjuk ke '{last_phase}' tapi file checkpoint tidak ada: {ckpt_path}")

    with open(ckpt_path) as f:
        slim_items = json.load(f)

    with open(latency_path) as f:
        latencies = json.load(f)

    return last_phase, slim_items, latencies, errors


def merge_schema_into_items(items: list, data: list, db_dir: str):
    for item, raw in zip(items, data):
        db_id   = item["db_id"]
        db_path = os.path.join(db_dir, db_id, f"{db_id}.sqlite")
        flat_schema, fk_dict, schema_dict = load_schema_from_db(db_path)
        item["flat_schema"]    = flat_schema
        item["fk_dict"]        = fk_dict          # overwrite — mungkin lebih akurat dari checkpoint
        item["schema_dict"]    = schema_dict
        item["schema_context"] = "\n".join(flat_schema)


# ============================================================
# INISIALISASI SISTEM
# ============================================================
def initialize_system(
    bam_path: str = BAM_MODEL_PATH,
    sam_path: str = SAM_MODEL_PATH,
    lom_path: str = LOM_MODEL_PATH,
    gen_path: str = GEN_MODEL_PATH,
) -> dict:
    log("Initializing system...")
    try:
        console.print("[bold blue]Memuat Generator (LLM)...[/bold blue]")
        generator = LocalModelInference(gen_path, device=LLM_DEVICE, verbose=True)

        console.print("[bold blue]Memuat BAM...[/bold blue]")
        bam = BAM(model_path=bam_path, device=SLM_DEVICE)

        console.print("[bold blue]Memuat SAM...[/bold blue]")
        sam = SAM(model_path=sam_path, device=SLM_DEVICE)

        console.print("[bold blue]Memuat LOM...[/bold blue]")
        lom = LOM(model_path=lom_path, device=SLM_DEVICE)

        console.print("[bold blue]Memuat RAG Retriever...[/bold blue]")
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
# BIRD EVALUATION RUNNER — PER-PHASE + RESUME
# ============================================================
def run_bird_evaluation_per_phase(
    models:      dict,
    data_config: dict,
    output_dir:  str,
    debug:       bool = False,
    limit:       int  = None,
    resume:      bool = False,
):
    os.makedirs(output_dir, exist_ok=True)

    dev_data_path = data_config["dev_data"]
    db_dir        = data_config["dev_db_dir"]

    if not os.path.exists(dev_data_path):
        raise FileNotFoundError(f"Dataset tidak ditemukan: {dev_data_path}")

    with open(dev_data_path) as f:
        data = json.load(f)

    if limit:
        data = data[:limit]
        console.print(f"[yellow]⚠  Limit aktif: hanya memproses {limit} query.[/yellow]")

    n = len(data)

    # ── Tentukan fase awal (resume atau fresh) ────────────────
    resume_from_phase = None   # fase pertama yang HARUS dijalankan
    items     = []
    latencies = {}
    errors    = 0

    if resume:
        try:
            last_phase, slim_items, latencies, errors = load_checkpoint(output_dir)
            resume_from_phase = PHASE_ORDER[PHASE_ORDER.index(last_phase) + 1]
            items = slim_items
            console.print(
                f"[bold yellow]🔄 Resume dari checkpoint.[/bold yellow]\n"
                f"   Fase terakhir selesai : [cyan]{last_phase}[/cyan]\n"
                f"   Lanjut ke fase        : [cyan]{resume_from_phase}[/cyan]\n"
                f"   Error terakumulasi    : {errors}\n"
            )
        except (FileNotFoundError, ValueError) as e:
            console.print(f"[bold red]Resume gagal: {e}[/bold red]")
            console.print("[yellow]Memulai dari awal...[/yellow]\n")
            resume = False
            resume_from_phase = None

    if not resume:
        console.print(f"[bold]Memproses {n} query dari BIRD dev-set (per-phase)...[/bold]\n")

    def phase_skipped(phase_id: str) -> bool:
        """True jika fase ini sudah selesai dan harus di-skip saat resume."""
        if resume_from_phase is None:
            return False
        return PHASE_ORDER.index(phase_id) < PHASE_ORDER.index(resume_from_phase)

    # ── Phase 0: Pre-load / rekonstruksi schema ───────────────
    console.print("[bold cyan]═══ Phase 0: Pre-loading semua query + schema ═══[/bold cyan]")
    phase0_start = time.perf_counter()
    gold_lines   = []

    if not resume:
        # Fresh run — bangun items dari nol
        for idx, raw in tqdm(enumerate(data), total=n, desc="Phase 0 – Load schema"):
            db_id    = raw["db_id"]
            question = raw["question"]
            evidence = raw.get("evidence", "")
            gold_sql = raw.get("SQL", "")
            gold_lines.append(f"{gold_sql}\t{db_id}\n")

            db_path = os.path.join(db_dir, db_id, f"{db_id}.sqlite")
            flat_schema, fk_dict, schema_dict = load_schema_from_db(db_path)

            items.append({
                "idx":            idx,
                "db_id":          db_id,
                "question":       question,
                "evidence":       evidence,
                "gold_sql":       gold_sql,
                "flat_schema":    flat_schema,
                "fk_dict":        fk_dict,
                "schema_dict":    schema_dict,
                "schema_context": "\n".join(flat_schema),
            })

        # Inisialisasi latency dari nol
        latencies = {
            str(i): {
                "db_id":         items[i]["db_id"],
                "question":      items[i]["question"],
                "phases_time_s": {},
                "total_time_s":  0.0,
            }
            for i in range(n)
        }
    else:
        # Resume — rekonstruksi schema ke items yang sudah ada
        console.print("[dim]  Rekonstruksi schema dari SQLite (tidak disimpan di checkpoint)...[/dim]")
        for raw in tqdm(data, total=n, desc="Phase 0 – Rebuild schema"):
            gold_lines.append(f"{raw.get('SQL','')}\t{raw['db_id']}\n")

        merge_schema_into_items(items, data, db_dir)

        # Pastikan latencies punya entry untuk semua idx
        for i in range(n):
            key = str(i)
            if key not in latencies:
                latencies[key] = {
                    "db_id":         items[i]["db_id"],
                    "question":      items[i]["question"],
                    "phases_time_s": {},
                    "total_time_s":  0.0,
                }

    phase0_time = time.perf_counter() - phase0_start
    console.print(f"[green]  ✓ Phase 0 selesai: {phase0_time:.2f}s[/green]\n")

    # ── Helper: catat latency ─────────────────────────────────
    def record(idx: int, phase: str, elapsed: float):
        latencies[str(idx)]["phases_time_s"][phase] = round(elapsed, 4)
        latencies[str(idx)]["total_time_s"] = round(
            sum(latencies[str(idx)]["phases_time_s"].values()), 4)

    # Wall-time per fase (hanya fase yang benar-benar dijalankan sesi ini)
    phase_times = {p: 0.0 for p in PHASE_ORDER}

    # ── Phase 1: Initial SQL (LLM) + RAG ─────────────────────
    if phase_skipped("phase1"):
        console.print("[dim]═══ Phase 1: Initial SQL — SKIP (sudah ada di checkpoint) ═══[/dim]\n")
    else:
        console.print("[bold cyan]═══ Phase 1: Initial SQL Generation (LLM) ═══[/bold cyan]")
        t_start = time.perf_counter()

        for item in tqdm(items, total=n, desc="Phase 1 – Initial SQL"):
            idx      = item["idx"]
            question = item["question"]
            evidence = item["evidence"]

            rag_t0 = time.perf_counter()
            try:
                rag_examples, _ = models['retriever'].retrieve_examples(question)
                rag_block = f"\n[REFERENCE EXAMPLES]\n{rag_examples}\n" if rag_examples else ""
            except Exception as e:
                logger.error(f"[idx={idx}] RAG error: {e}")
                rag_block = ""
            record(idx, "rag_retrieval", time.perf_counter() - rag_t0)

            gen_t0 = time.perf_counter()
            try:
                init_prompt = initial_sql_prompt.format(
                    schema=item["schema_context"],
                    rag_block=rag_block,
                    question=question,
                    evidence=evidence,
                )
                if debug:
                    console.print(Panel(init_prompt,
                        title="[bold white on dark_blue] PROMPT → LLM: Initial SQL [/bold white on dark_blue]",
                        border_style="bright_black"))
                _, initial_sql_raw, _ = models['generator'].generate_data(init_prompt)
                initial_sql = clean_sql(initial_sql_raw)
            except Exception as e:
                logger.error(f"[idx={idx}] Phase 1 error: {e}")
                initial_sql = "SELECT 1;"
                errors += 1

            record(idx, "initial_generation", time.perf_counter() - gen_t0)
            item["initial_sql"] = initial_sql

            if debug:
                console.print(Panel(f"[bold]Initial SQL:[/bold]\n{initial_sql}",
                    title=f"[yellow]Phase 1 – idx={idx}[/yellow]", border_style="yellow"))

            highlighted_list = get_highlighted_schema(item["schema_dict"], initial_sql)
            item["highlighted_schema"] = "\n".join(highlighted_list)

        phase_times["phase1"] = time.perf_counter() - t_start
        console.print(f"[green]  ✓ Phase 1 selesai: {phase_times['phase1']:.2f}s  "
                      f"(avg {phase_times['phase1']/n:.2f}s/query)[/green]\n")
        save_checkpoint(output_dir, "phase1", items, latencies, errors)

    # ── Phase 2: BAM sql2traj ─────────────────────────────────
    if phase_skipped("phase2"):
        console.print("[dim]═══ Phase 2: BAM sql2traj — SKIP (sudah ada di checkpoint) ═══[/dim]\n")
    else:
        console.print("[bold cyan]═══ Phase 2: BAM sql2traj ═══[/bold cyan]")
        t_start = time.perf_counter()

        for item in tqdm(items, total=n, desc="Phase 2 – BAM sql2traj"):
            idx = item["idx"]
            t0  = time.perf_counter()
            try:
                if debug:
                    console.print(Panel(
                        sql2sr_prompt.format(schema=item["schema_context"], sql=item["initial_sql"]),
                        title="[bold white on purple] PROMPT → BAM: sql2traj [/bold white on purple]",
                        border_style="magenta"))
                sr_initial = models['bam'].sql2traj_single(
                    sql=item["initial_sql"],
                    schema_info=item["schema_context"]
                )["response"]
            except Exception as e:
                logger.error(f"[idx={idx}] Phase 2 error: {e}")
                sr_initial = ""
                errors += 1

            record(idx, "bam_sql2traj", time.perf_counter() - t0)
            item["sr_initial"] = sr_initial

            if debug:
                console.print(Panel(sr_initial,
                    title=f"[bold magenta]Phase 2 – BAM sql2traj – idx={idx}[/bold magenta]",
                    border_style="magenta"))

        phase_times["phase2"] = time.perf_counter() - t_start
        console.print(f"[green]  ✓ Phase 2 selesai: {phase_times['phase2']:.2f}s  "
                      f"(avg {phase_times['phase2']/n:.2f}s/query)[/green]\n")
        save_checkpoint(output_dir, "phase2", items, latencies, errors)

    # ── Phase 3a: BAM mask_traj ───────────────────────────────
    if phase_skipped("phase3a"):
        console.print("[dim]═══ Phase 3a: BAM mask_traj — SKIP (sudah ada di checkpoint) ═══[/dim]\n")
    else:
        console.print("[bold cyan]═══ Phase 3a: BAM mask_traj ═══[/bold cyan]")
        t_start = time.perf_counter()

        for item in tqdm(items, total=n, desc="Phase 3a – BAM mask"):
            idx = item["idx"]
            t0  = time.perf_counter()
            try:
                if debug:
                    _sr = (models['bam'].re_keywords(item["sr_initial"], "SR")
                           if "```SR" in item["sr_initial"] else item["sr_initial"])
                    console.print(Panel(mask_schema_prompt.format(sr=_sr),
                        title="[bold white on purple] PROMPT → BAM: mask_traj [/bold white on purple]",
                        border_style="magenta"))
                sr_masked = models['bam'].mask_traj_single(
                    sr_text=item["sr_initial"]
                )["response"]
            except Exception as e:
                logger.error(f"[idx={idx}] Phase 3a error: {e}")
                sr_masked = ""
                errors += 1

            record(idx, "bam_mask", time.perf_counter() - t0)
            item["sr_masked"] = sr_masked

            if debug:
                console.print(Panel(sr_masked,
                    title=f"[bold magenta]Phase 3a – BAM mask – idx={idx}[/bold magenta]",
                    border_style="magenta"))

        phase_times["phase3a"] = time.perf_counter() - t_start
        console.print(f"[green]  ✓ Phase 3a selesai: {phase_times['phase3a']:.2f}s  "
                      f"(avg {phase_times['phase3a']/n:.2f}s/query)[/green]\n")
        save_checkpoint(output_dir, "phase3a", items, latencies, errors)

    # ── Phase 3b: SAM schema_augment ─────────────────────────
    if phase_skipped("phase3b"):
        console.print("[dim]═══ Phase 3b: SAM schema_augment — SKIP (sudah ada di checkpoint) ═══[/dim]\n")
    else:
        console.print("[bold cyan]═══ Phase 3b: SAM schema_augment ═══[/bold cyan]")
        t_start = time.perf_counter()

        for item in tqdm(items, total=n, desc="Phase 3b – SAM augment"):
            idx = item["idx"]
            t0  = time.perf_counter()
            try:
                if debug:
                    _m = (models['sam'].re_keywords(item["sr_masked"], "SR")
                          if "```SR" in item["sr_masked"] else item["sr_masked"])
                    console.print(Panel(
                        fill_in_schema_prompt.format(
                            schema=item["schema_context"],
                            highlighted_schema=item["highlighted_schema"],
                            question=item["question"],
                            evidence=item["evidence"],
                            masked_sr=_m,
                        ),
                        title="[bold white on blue] PROMPT → SAM: schema_augment [/bold white on blue]",
                        border_style="blue"))
                sr_augmented = models['sam'].schema_augment_single(
                    full_schema=item["schema_context"],
                    highlighted_schema=item["highlighted_schema"],
                    question=item["question"],
                    evidence=item["evidence"],
                    masked_sr=item["sr_masked"]
                )["response"]
            except Exception as e:
                logger.error(f"[idx={idx}] Phase 3b error: {e}")
                sr_augmented = ""
                errors += 1

            record(idx, "sam_augment", time.perf_counter() - t0)
            item["sr_augmented"] = sr_augmented

            if debug:
                console.print(Panel(sr_augmented,
                    title=f"[bold blue]Phase 3b – SAM augment – idx={idx}[/bold blue]",
                    border_style="blue"))

        phase_times["phase3b"] = time.perf_counter() - t_start
        console.print(f"[green]  ✓ Phase 3b selesai: {phase_times['phase3b']:.2f}s  "
                      f"(avg {phase_times['phase3b']/n:.2f}s/query)[/green]\n")
        save_checkpoint(output_dir, "phase3b", items, latencies, errors)

    # ── Phase 4: LOM modify_traj ──────────────────────────────
    if phase_skipped("phase4"):
        console.print("[dim]═══ Phase 4: LOM modify_traj — SKIP (sudah ada di checkpoint) ═══[/dim]\n")
    else:
        console.print("[bold cyan]═══ Phase 4: LOM modify_traj ═══[/bold cyan]")
        t_start = time.perf_counter()

        for item in tqdm(items, total=n, desc="Phase 4 – LOM modify"):
            idx = item["idx"]
            t0  = time.perf_counter()
            try:
                if debug:
                    _a = (models['lom'].re_keywords(item["sr_augmented"], "SR")
                          if "```SR" in item["sr_augmented"] else item["sr_augmented"])
                    console.print(Panel(
                        sr2sr_prompt.format(
                            schema=item["schema_context"],
                            question=item["question"],
                            evidence=item["evidence"],
                            sr=_a,
                        ),
                        title="[bold white on green] PROMPT → LOM: modify_traj [/bold white on green]",
                        border_style="green"))
                final_reasoning = models['lom'].modify_traj_single(
                    schema_text=item["schema_context"],
                    question=item["question"],
                    evidence=item["evidence"],
                    sr_text=item["sr_augmented"]
                )["response"]
            except Exception as e:
                logger.error(f"[idx={idx}] Phase 4 error: {e}")
                final_reasoning = ""
                errors += 1

            record(idx, "lom_modify", time.perf_counter() - t0)
            item["final_reasoning"] = final_reasoning

            if debug:
                console.print(Panel(final_reasoning,
                    title=f"[bold green]Phase 4 – LOM modify – idx={idx}[/bold green]",
                    border_style="green"))

        phase_times["phase4"] = time.perf_counter() - t_start
        console.print(f"[green]  ✓ Phase 4 selesai: {phase_times['phase4']:.2f}s  "
                      f"(avg {phase_times['phase4']/n:.2f}s/query)[/green]\n")
        save_checkpoint(output_dir, "phase4", items, latencies, errors)

    # ── Phase 5: Final SQL (LLM) ──────────────────────────────
    if phase_skipped("phase5"):
        console.print("[dim]═══ Phase 5: Final SQL — SKIP (sudah ada di checkpoint) ═══[/dim]\n")
    else:
        console.print("[bold cyan]═══ Phase 5: Final SQL Generation (LLM) ═══[/bold cyan]")
        t_start = time.perf_counter()

        predictions: dict = {}

        for item in tqdm(items, total=n, desc="Phase 5 – Final SQL"):
            idx = item["idx"]
            t0  = time.perf_counter()
            try:
                final_prompt = ft_sr_to_sql.format(
                    schema=item["schema_context"],
                    fk_dic=item["fk_dict"],
                    question=item["question"],
                    evidence=item["evidence"],
                    sr=item["final_reasoning"],
                )
                if debug:
                    console.print(Panel(final_prompt,
                        title="[bold white on dark_blue] PROMPT → LLM: Final SQL [/bold white on dark_blue]",
                        border_style="bright_black"))
                _, final_sql_raw, _ = models['generator'].generate_data(final_prompt)
                final_sql = clean_sql(final_sql_raw)
            except Exception as e:
                logger.error(f"[idx={idx}] Phase 5 error: {e}")
                final_sql = "SELECT 1;"
                errors += 1

            record(idx, "final_sql", time.perf_counter() - t0)
            predictions[str(idx)] = f"{final_sql}\t----- bird -----\t{item['db_id']}"

            if debug:
                console.print(Panel(
                    f"[bold]Q:[/bold]    {item['question']}\n"
                    f"[bold]Gold:[/bold]  {item['gold_sql']}\n"
                    f"[bold]Pred:[/bold]  {final_sql}",
                    title=f"[cyan]Item {idx} | {item['db_id']}[/cyan]",
                    border_style="cyan"))

        phase_times["phase5"] = time.perf_counter() - t_start
        console.print(f"[green]  ✓ Phase 5 selesai: {phase_times['phase5']:.2f}s  "
                      f"(avg {phase_times['phase5']/n:.2f}s/query)[/green]\n")
        save_checkpoint(output_dir, "phase5", items, latencies, errors)

    # ── Simpan output final ───────────────────────────────────
    # Jika resume dan phase5 di-skip, rekonstruksi predictions dari items
    if phase_skipped("phase5"):
        predictions = {
            str(item["idx"]): f"{item.get('final_sql', 'SELECT 1;')}\t----- bird -----\t{item['db_id']}"
            for item in items
        }

    total_runtime = phase0_time + sum(phase_times.values())

    # Rata-rata waktu per fase
    total_phases_time: dict = {}
    valid_lat = 0
    for val in latencies.values():
        if val["phases_time_s"]:
            valid_lat += 1
            for ph, pt in val["phases_time_s"].items():
                total_phases_time[ph] = total_phases_time.get(ph, 0) + pt
    avg_phases_time = {ph: round(t / max(1, valid_lat), 3)
                       for ph, t in total_phases_time.items()}

    pred_path      = os.path.join(output_dir, "final_sql.json")
    gold_path      = os.path.join(output_dir, "gold.sql")
    metrics_path   = os.path.join(output_dir, "metrics.json")
    latencies_path = os.path.join(output_dir, "latency_log.json")

    with open(pred_path, "w") as f:
        json.dump(predictions, f, indent=2)
    with open(gold_path, "w") as f:
        f.writelines(gold_lines)
    with open(latencies_path, "w") as f:
        json.dump(latencies, f, indent=2)

    metrics = {
        "execution_mode":      "per_phase",
        "resumed":             resume,
        "total_queries":       n,
        "errors":              errors,
        "total_runtime_s":     round(total_runtime, 2),
        "avg_per_query_s":     round(total_runtime / max(1, n), 3),
        "phase_wall_time_s":   {k: round(v, 2) for k, v in phase_times.items()},
        "avg_phases_time_s":   avg_phases_time,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)

    console.print(f"\n[bold green]✅ Evaluasi selesai![/bold green]")
    console.print(f"  Final SQL  → {pred_path}")
    console.print(f"  Gold SQL   → {gold_path}")
    console.print(f"  Latencies  → {latencies_path}")
    console.print(f"  Metrics    → {metrics_path}")
    console.print(f"  Checkpoint → {get_ckpt_dir(output_dir)}/")
    console.print(
        f"  Runtime    : {total_runtime:.2f}s  |  "
        f"avg/query: {total_runtime/max(1,n):.2f}s  |  "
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
        help="Path ke checkpoint model BAM."
    )
    parser.add_argument(
        "--sam_model_path", type=str, default=SAM_MODEL_PATH,
        help="Path ke checkpoint model SAM."
    )
    parser.add_argument(
        "--lom_model_path", type=str, default=LOM_MODEL_PATH,
        help="Path ke checkpoint model LOM."
    )
    parser.add_argument(
        "--gen_model_path", type=str, default=GEN_MODEL_PATH,
        help="Path ke LLM generator."
    )
    parser.add_argument(
        "--output_dir", type=str, required=True,
        help="Direktori output (final_sql.json, gold.sql, metrics.json, checkpoint/)."
    )
    parser.add_argument(
        "--resume", action="store_true",
        help=(
            "Lanjutkan dari checkpoint terakhir di <output_dir>/checkpoint/. "
            "Jika tidak ada checkpoint, otomatis mulai dari awal."
        ),
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Cetak detail prompt & output setiap query."
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Batasi jumlah query (default: semua)."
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

    data_config_path = os.path.abspath(opt.data_config_path)
    if not os.path.exists(data_config_path):
        raise FileNotFoundError(f"data_config.json tidak ditemukan: {data_config_path}")

    with open(data_config_path) as f:
        data_config = json.load(f)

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
    console.print(f"  resume       : {opt.resume}")
    console.print(f"  debug        : {opt.debug}")
    console.print(f"  limit        : {opt.limit or 'semua'}")
    console.print("[bold]==================================[/bold]\n")

    limit_val = opt.limit if opt.limit else (5 if opt.debug else None)

    models = initialize_system(
        bam_path=os.path.abspath(opt.bam_model_path),
        sam_path=os.path.abspath(opt.sam_model_path),
        lom_path=os.path.abspath(opt.lom_model_path),
        gen_path=os.path.abspath(opt.gen_model_path),
    )

    run_bird_evaluation_per_phase(
        models=models,
        data_config=data_config,
        output_dir=os.path.abspath(opt.output_dir),
        debug=opt.debug,
        limit=limit_val,
        resume=opt.resume,
    )