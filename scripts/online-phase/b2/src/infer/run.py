import sys
import os
import json
import time
import argparse
import re
import gc
import torch
from collections import defaultdict
from src.infer.share_models import BAM, LOM, SAM, print_debug_batch
from src.utils import re_keywords, generate_pk_fk, save_jsonl, load_jsonl
from src.prompts.for_infer import ft_sr_to_sql
from src.call_models.call_local_model import api_infer


# ──────────────────────────────────────────────
# Utility Functions
# ──────────────────────────────────────────────

def get_column_meanings(question_info, related_columns, column_meaning_json):
    desc_prompt = ""
    db_id       = question_info['db_id']
    schema_list = [res.split('.') for res in related_columns]
    for table, column in schema_list:
        try:
            meaning = column_meaning_json[f"{db_id}|{table}|{column}"]
            meaning = meaning[1:] if meaning[0] == '#' else meaning
            table   = f"`{table}`"  if ' ' in table  else table
            column  = f"`{column}`" if ' ' in column else column
            desc_prompt += f"# {table}.{column}: {meaning}\n"
        except KeyError:
            continue
    return desc_prompt


def schema_s2t(schema_list):
    final_schema = []
    for schema in schema_list:
        table, column = schema.split('.')
        table  = f"`{table}`"  if ' ' in table  else table
        column = f"`{column}`" if ' ' in column else column
        final_schema.append([table, column])
    return final_schema


def postprocess_sql(sql_jsonl, data_json):
    final_sql = {}
    for idx, content in enumerate(sql_jsonl):
        ori_sql = content['response']
        match   = re.search(r"```sqlite(.*?)```", ori_sql, re.DOTALL)
        sql     = match.group(1).strip() if match else None
        if not sql:
            match = re.search(r"```sql(.*?)```", ori_sql, re.DOTALL)
            sql   = match.group(1).strip() if match else None
        if not sql:
            match = re.search(r"```(.*?)```", ori_sql, re.DOTALL)
            sql   = match.group(1).strip() if match else None
        if not sql:
            sql = ori_sql.split('\n\nsqlite\n')[-1].strip()
        sql          = sql + '\t----- bird -----\t' + data_json[idx]['db_id']
        final_sql[idx] = sql
    return final_sql


# ──────────────────────────────────────────────
# Difficulty Loading — index-based (flat list)
# ──────────────────────────────────────────────

def load_difficulty_list(complexity_reference_path):
    """
    Load difficulty labels dari dev_relabel.json sebagai flat list.
    Urutan list sesuai dengan urutan input SQL (index-aligned).

    Returns:
        list of str, contoh: ['simple', 'simple', 'moderate', 'challenging', ...]
    """
    try:
        with open(complexity_reference_path, 'r') as f:
            data = json.load(f)

        if isinstance(data, list):
            difficulty_list = [item.get('difficulty', 'unknown') for item in data]
        else:
            raise ValueError("Format dev_relabel.json tidak dikenali (bukan list).")

        # Ringkasan
        counts = defaultdict(int)
        for d in difficulty_list:
            counts[d] += 1
        total = len(difficulty_list)
        print(f"\n✓ Loaded difficulty list: {total} samples")
        for diff in ['simple', 'moderate', 'challenging', 'unknown']:
            if counts[diff]:
                print(f"  - {diff:<12}: {counts[diff]:>5} ({counts[diff]/total*100:.1f}%)")
        return difficulty_list

    except FileNotFoundError:
        print(f"⚠ Complexity reference file not found: {complexity_reference_path}")
        print("  Using 'unknown' difficulty for all samples")
        return []


# ──────────────────────────────────────────────
# Model Memory Management
# ──────────────────────────────────────────────

def unload_model(model, model_name="Model"):
    try:
        if hasattr(model, 'model') and model.model is not None:
            del model.model
            model.model = None
        if hasattr(model, 'tokenizer'):
            del model.tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        gc.collect()
        print(f"✓ {model_name} unloaded from memory")
    except Exception as e:
        print(f"⚠ Error unloading {model_name}: {str(e)}")


# ──────────────────────────────────────────────
# Per-Difficulty Latency Tracking
# ──────────────────────────────────────────────

def init_difficulty_stats():
    return defaultdict(lambda: {
        "count":           0,
        "total_time":      0.0,
        "bam_time":        0.0,
        "sam_time":        0.0,
        "lom_time":        0.0,
        "generator_time":  0.0
    })


def accumulate_difficulty_stats(by_difficulty, difficulty_list,
                                 per_sample_bam, per_sample_sam,
                                 per_sample_lom, per_sample_gen):
    """
    Akumulasi latensi tiap stage ke bucket difficulty masing-masing sample.
    Menggunakan index langsung (tidak perlu db_id mapping) karena
    difficulty_list sudah sejajar dengan urutan input SQL.

    Args:
        by_difficulty   : dict hasil init_difficulty_stats()
        difficulty_list : list difficulty per index ['simple', 'moderate', ...]
        per_sample_bam  : list float latensi BAM per sample (detik)
        per_sample_sam  : list float latensi SAM per sample (detik)
        per_sample_lom  : list float latensi LOM per sample (detik)
        per_sample_gen  : list float latensi Generator per sample (detik)
    """
    num_samples = len(difficulty_list)
    for idx in range(num_samples):
        difficulty = difficulty_list[idx] if idx < len(difficulty_list) else 'unknown'

        t_bam   = per_sample_bam[idx] if idx < len(per_sample_bam) else 0.0
        t_sam   = per_sample_sam[idx] if idx < len(per_sample_sam) else 0.0
        t_lom   = per_sample_lom[idx] if idx < len(per_sample_lom) else 0.0
        t_gen   = per_sample_gen[idx] if idx < len(per_sample_gen) else 0.0
        t_total = t_bam + t_sam + t_lom + t_gen

        by_difficulty[difficulty]["count"]          += 1
        by_difficulty[difficulty]["total_time"]     += t_total
        by_difficulty[difficulty]["bam_time"]       += t_bam
        by_difficulty[difficulty]["sam_time"]       += t_sam
        by_difficulty[difficulty]["lom_time"]       += t_lom
        by_difficulty[difficulty]["generator_time"] += t_gen


def write_difficulty_stats_report(by_difficulty, total_samples,
                                   total_runtime, output_dir):
    stats_path = os.path.join(output_dir, "stats_by_difficulty.txt")
    with open(stats_path, "w") as f:
        f.write("=" * 70 + "\n")
        f.write("SHARE PIPELINE - PER-DIFFICULTY LATENCY REPORT\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total Samples  : {total_samples}\n")
        f.write(f"Total Runtime  : {total_runtime:.2f} seconds\n")
        f.write(f"Avg per Sample : {total_runtime / max(1, total_samples):.3f}s\n\n")
        f.write("-" * 70 + "\n")
        f.write("PER-DIFFICULTY BREAKDOWN:\n")
        f.write("-" * 70 + "\n\n")

        for difficulty in ["simple", "moderate", "challenging", "unknown"]:
            stats = by_difficulty.get(difficulty)
            if stats is None or stats["count"] == 0:
                continue
            count = stats["count"]
            f.write(f"[{difficulty.upper()}]\n")
            f.write(f"  Queries              : {count}\n")
            f.write(f"  Percentage           : {(count/total_samples)*100:.1f}%\n")
            f.write(f"  Avg Total Time       : {stats['total_time']     / count:.3f}s\n")
            f.write(f"  Avg BAM Time         : {stats['bam_time']       / count:.3f}s\n")
            f.write(f"  Avg SAM Time         : {stats['sam_time']       / count:.3f}s\n")
            f.write(f"  Avg LOM Time         : {stats['lom_time']       / count:.3f}s\n")
            f.write(f"  Avg Generator        : {stats['generator_time'] / count:.3f}s\n\n")

    print(f"✓ Per-difficulty stats saved to {stats_path}")


def display_difficulty_stats_table(by_difficulty, total_samples):
    header = (f"{'Difficulty':<14} {'Count':>8} {'%':>6} "
              f"{'Avg Total':>11} {'Avg BAM':>9} {'Avg SAM':>9} "
              f"{'Avg LOM':>9} {'Avg Gen':>9}")
    sep = "-" * len(header)

    print("\n" + sep)
    print("  PERFORMANCE BY DIFFICULTY")
    print(sep)
    print(header)
    print(sep)

    for difficulty in ["simple", "moderate", "challenging", "unknown"]:
        stats = by_difficulty.get(difficulty)
        if stats is None or stats["count"] == 0:
            continue
        count      = stats["count"]
        percentage = (count / max(1, total_samples)) * 100
        print(
            f"{difficulty:<14} {count:>8} {percentage:>5.1f}% "
            f"{stats['total_time']     / count:>10.3f}s "
            f"{stats['bam_time']       / count:>8.3f}s "
            f"{stats['sam_time']       / count:>8.3f}s "
            f"{stats['lom_time']       / count:>8.3f}s "
            f"{stats['generator_time'] / count:>8.3f}s"
        )
    print(sep + "\n")


# ──────────────────────────────────────────────
# Generator Debug Helper
# ──────────────────────────────────────────────

def print_debug_generator(prompt_list, sql_list, per_sample_times,
                           difficulty_list=None, max_show=5):
    """
    Debug output khusus untuk stage Generator.

    Args:
        prompt_list      : list dict {'idx', 'prompt'}
        sql_list         : list dict {'response'} hasil api_infer
        per_sample_times : list float waktu per sample (detik)
        difficulty_list  : list difficulty per index, opsional
        max_show         : maksimum sample yang ditampilkan
    """
    sep  = "=" * 70
    sep2 = "-" * 70
    print(f"\n{sep}")
    print(f"  DEBUG [GENERATOR] — menampilkan {min(max_show, len(prompt_list))} sample pertama")
    print(sep)

    for i, (item, sql_item) in enumerate(zip(prompt_list, sql_list)):
        if i >= max_show:
            break
        idx        = item.get('idx', i)
        t          = per_sample_times[i] if i < len(per_sample_times) else 0.0
        difficulty = difficulty_list[idx] if difficulty_list and idx < len(difficulty_list) else "unknown"

        print(f"\n[Sample #{idx}] difficulty={difficulty.upper()}  latency={t:.3f}s")
        print(sep2)

        prompt_preview = item.get('prompt', '')
        if len(prompt_preview) > 400:
            prompt_preview = prompt_preview[:400] + "\n... (truncated)"
        print(">> PROMPT:")
        print(prompt_preview)
        print(sep2)

        response_text = sql_item.get('response', '')
        if len(response_text) > 600:
            response_text = response_text[:600] + "\n... (truncated)"
        print(">> SQL RESPONSE:")
        print(response_text)
        print(sep2)

    if per_sample_times:
        print(f"\n  [GENERATOR] Avg latency : {sum(per_sample_times)/len(per_sample_times):.3f}s")
        print(f"  [GENERATOR] Min / Max   : {min(per_sample_times):.3f}s / {max(per_sample_times):.3f}s")
    print(sep + "\n")


# ──────────────────────────────────────────────
# Main Pipeline
# ──────────────────────────────────────────────

def run_inference(bam, sam, lom, output_dir,
                  difficulty_list=None, resume_from="bam",
                  debug=False, debug_max_show=5):
    """
    Run complete inference pipeline dengan memory optimization dan
    per-sample latency tracking per difficulty.

    Args:
        bam             : BAM model instance
        sam             : SAM model instance
        lom             : LOM model instance
        output_dir      : Output directory path
        difficulty_list : Flat list difficulty per index (dari dev_relabel.json)
        resume_from     : Checkpoint untuk resume ("bam", "sam", "lom", "generator")
        debug           : Aktifkan debug output per batch
        debug_max_show  : Jumlah sample yang ditampilkan saat debug (default 5)
    """
    if difficulty_list is None:
        difficulty_list = []

    # Paths
    original_traj_save_path     = os.path.join(output_dir, 'original_traj.jsonl')
    masked_traj_save_path       = os.path.join(output_dir, 'masked_traj.jsonl')
    intermediate_traj_save_path = os.path.join(output_dir, 'intermediate_traj.jsonl')
    augmented_schema_path       = os.path.join(output_dir, 'augmented_schema.json')
    final_traj_save_path        = os.path.join(output_dir, 'final_traj.jsonl')
    prompt_save_path            = os.path.join(output_dir, 'prompts_for_generator.jsonl')
    final_sql_save_path         = os.path.join(output_dir, 'final_sql.json')

    num_samples = len(bam.data_json)
    print(f"\n{'='*70}")
    print(f"SHARE PIPELINE INFERENCE - Memory Optimized + Per-Sample Tracking")
    print(f"{'='*70}")
    print(f"Total samples to process : {num_samples}")
    print(f"Debug mode               : {'ON (max_show=' + str(debug_max_show) + ')' if debug else 'OFF'}")
    print(f"{'='*70}\n")

    # ── Placeholder per-sample times (diisi tiap stage) ──────────────────
    per_sample_bam_sql2traj  = [0.0] * num_samples
    per_sample_bam_masktraj  = [0.0] * num_samples
    per_sample_sam           = [0.0] * num_samples
    per_sample_lom           = [0.0] * num_samples
    per_sample_gen           = [0.0] * num_samples

    # ── BAM Stage ──────────────────────────────────────────────────────
    print("[STAGE 1/4] BAM - Trajectory Generation")
    print("-" * 70)
    t0_bam = time.time()

    if resume_from == "bam" or not os.path.exists(masked_traj_save_path):
        # sql2traj
        original_traj_list, times_sql2traj = bam.sql2traj(
            save_path=original_traj_save_path,
            difficulty_list=difficulty_list,
            debug=debug
        )
        per_sample_bam_sql2traj = times_sql2traj

        # mask_traj
        masked_traj_list, times_masktraj = bam.mask_traj(
            original_traj_list,
            masked_traj_save_path,
            difficulty_list=difficulty_list,
            debug=debug
        )
        per_sample_bam_masktraj = times_masktraj

        print(f"✓ BAM completed")
    else:
        print("⊘ Skipping BAM, loading existing masked trajectory...")
        masked_traj_list = load_jsonl(masked_traj_save_path)

    t1_bam   = time.time()
    time_bam = t1_bam - t0_bam

    # Gabung waktu sql2traj + mask_traj sebagai total BAM per sample
    per_sample_bam = [
        per_sample_bam_sql2traj[i] + per_sample_bam_masktraj[i]
        for i in range(num_samples)
    ]

    print(f"⏱ BAM Stage Time: {time_bam:.2f}s  "
          f"(avg {sum(per_sample_bam)/max(1,len(per_sample_bam)):.3f}s/sample)\n")

    unload_model(bam, "BAM")

    # ── SAM Stage ──────────────────────────────────────────────────────
    print("[STAGE 2/4] SAM - Schema Augmentation")
    print("-" * 70)
    t0_sam = time.time()

    if resume_from in ["bam", "sam"] or not os.path.exists(augmented_schema_path):
        augmented_schema, intermediate_traj_list, per_sample_sam = sam.get_augmented_schema(
            masked_traj_list,
            augmentation_response_path=intermediate_traj_save_path,
            final_schema_path=augmented_schema_path,
            difficulty_list=difficulty_list,
            debug=debug
        )
        print(f"✓ SAM completed")
    else:
        print("⊘ Skipping SAM, loading existing intermediate trajectory and augmented schema...")
        augmented_schema       = json.load(open(augmented_schema_path))
        intermediate_traj_list = load_jsonl(intermediate_traj_save_path)

    t1_sam   = time.time()
    time_sam = t1_sam - t0_sam
    print(f"⏱ SAM Stage Time: {time_sam:.2f}s  "
          f"(avg {sum(per_sample_sam)/max(1,len(per_sample_sam)):.3f}s/sample)\n")

    unload_model(sam, "SAM")

    # ── LOM Stage ──────────────────────────────────────────────────────
    print("[STAGE 3/4] LOM - Trajectory Modification")
    print("-" * 70)
    t0_lom = time.time()

    if resume_from in ["bam", "sam", "lom"] or not os.path.exists(final_traj_save_path):
        final_traj, per_sample_lom = lom.modify_traj(
            augmented_schema, intermediate_traj_list,
            save_path=final_traj_save_path,
            difficulty_list=difficulty_list,
            debug=debug
        )
        print(f"✓ LOM completed")
    else:
        print("⊘ Skipping LOM, loading existing final trajectory...")
        final_traj = load_jsonl(final_traj_save_path)

    t1_lom   = time.time()
    time_lom = t1_lom - t0_lom
    print(f"⏱ LOM Stage Time: {time_lom:.2f}s  "
          f"(avg {sum(per_sample_lom)/max(1,len(per_sample_lom)):.3f}s/sample)\n")

    unload_model(lom, "LOM")

    # ── Build Prompts ───────────────────────────────────────────────────
    print("[STAGE 3.5/4] Prompt Building")
    print("-" * 70)
    prompt_list = []
    for idx, info in enumerate(bam.data_json):
        aug_schema         = augmented_schema[str(idx)]
        processed_schema   = schema_s2t(aug_schema)
        schema             = [f"{t}.{c}" for t, c in processed_schema]
        _, fk_dict         = generate_pk_fk(info, bam.table_json)
        column_description = get_column_meanings(info, aug_schema, bam.column_meaning_json)
        question           = info['question']
        evidence           = info['evidence']
        traj               = re_keywords(final_traj[idx]['response'], 'SR')
        prompt             = ft_sr_to_sql.format(
            schema=schema, fk_dic=fk_dict,
            column_description=column_description,
            question=question, evidence=evidence,
            sr=traj
        )
        prompt_list.append({'idx': idx, 'prompt': prompt})

    save_jsonl(prompt_list, prompt_save_path)
    print(f"✓ Prompts built and saved to {prompt_save_path}\n")

    # ── Generator Stage ─────────────────────────────────────────────────
    print("[STAGE 4/4] SQL Generator - LLM Inference")
    print("-" * 70)
    t0_gen = time.time()

    if resume_from in ["bam", "sam", "lom", "generator"] or not os.path.exists(final_sql_save_path):
        # api_infer diasumsikan mengembalikan (responses, per_sample_times)
        # Jika api_infer belum return times, wrap dengan timer manual di bawah
        final_sql_list, per_sample_gen = api_infer(
            prompt_jsonl=prompt_list, enable_thinking=True
        )
        processed_final_sql = postprocess_sql(final_sql_list, bam.data_json)
        with open(final_sql_save_path, 'w') as f:
            json.dump(processed_final_sql, f, indent=4)
        print(f"✓ Final SQL generated and saved to {final_sql_save_path}")

        if debug:
            print_debug_generator(
                prompt_list, final_sql_list, per_sample_gen,
                difficulty_list=difficulty_list,
                max_show=debug_max_show
            )
    else:
        print("⊘ Skipping Generator, loading existing final SQL...")
        with open(final_sql_save_path, 'r') as f:
            processed_final_sql = json.load(f)

    t1_gen         = time.time()
    time_generator = t1_gen - t0_gen
    print(f"⏱ Generator Stage Time: {time_generator:.2f}s  "
          f"(avg {sum(per_sample_gen)/max(1,len(per_sample_gen)):.3f}s/sample)\n")

    # ── Per-Difficulty Accumulation ─────────────────────────────────────
    print("[ANALYSIS] Computing Per-Difficulty Latency")
    print("-" * 70)

    by_difficulty = init_difficulty_stats()
    accumulate_difficulty_stats(
        by_difficulty, difficulty_list,
        per_sample_bam, per_sample_sam,
        per_sample_lom, per_sample_gen
    )

    # ── Metrics Summary ─────────────────────────────────────────────────
    correction_total = time_bam + time_sam + time_lom
    total_pipeline   = correction_total + time_generator

    metrics_summary = {
        "total_samples": num_samples,
        "overall_latency": {
            "bam_seconds":             round(time_bam,       4),
            "sam_seconds":             round(time_sam,       4),
            "lom_seconds":             round(time_lom,       4),
            "generator_seconds":       round(time_generator, 4),
            "total_pipeline_seconds":  round(total_pipeline, 4),
            "avg_per_sample_seconds":  round(total_pipeline / num_samples, 4)
        },
        "latency_per_sample_seconds": {
            "bam":            round(sum(per_sample_bam) / max(1, num_samples), 4),
            "sam":            round(sum(per_sample_sam) / max(1, num_samples), 4),
            "lom":            round(sum(per_sample_lom) / max(1, num_samples), 4),
            "generator":      round(sum(per_sample_gen) / max(1, num_samples), 4),
            "total_pipeline": round(total_pipeline / num_samples, 4)
        },
        "correction_bam_to_lom_seconds": {
            "total":          round(correction_total, 4),
            "avg_per_sample": round(correction_total / num_samples, 4)
        },
        "latency_by_difficulty": {
            diff: {
                "count":        s["count"],
                "percentage":   round((s["count"] / max(1, num_samples)) * 100, 2),
                "avg_total_s":  round(s["total_time"]     / max(1, s["count"]), 4),
                "avg_bam_s":    round(s["bam_time"]       / max(1, s["count"]), 4),
                "avg_sam_s":    round(s["sam_time"]       / max(1, s["count"]), 4),
                "avg_lom_s":    round(s["lom_time"]       / max(1, s["count"]), 4),
                "avg_generator_s": round(s["generator_time"] / max(1, s["count"]), 4),
            }
            for diff, s in by_difficulty.items() if s["count"] > 0
        }
    }

    metrics_save_path = os.path.join(output_dir, 'metrics_summary.json')
    with open(metrics_save_path, 'w') as f:
        json.dump(metrics_summary, f, indent=4)
    print(f"✓ Metrics summary saved to {metrics_save_path}\n")

    write_difficulty_stats_report(by_difficulty, num_samples, total_pipeline, output_dir)
    display_difficulty_stats_table(by_difficulty, num_samples)

    print("=" * 70)
    print("INFERENCE PIPELINE COMPLETED")
    print("=" * 70)
    print(f"Total Pipeline Time : {total_pipeline:.2f}s")
    print(f"Avg per Sample      : {(total_pipeline / num_samples):.3f}s")
    print(f"Throughput          : {(num_samples / total_pipeline):.2f} samples/sec")
    print("=" * 70 + "\n")

    return processed_final_sql


# ──────────────────────────────────────────────
# CLI Argument Parser
# ──────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="SHARE Pipeline Inference - Memory Optimized with Per-Sample Complexity Tracking"
    )
    parser.add_argument('--data_config_path',         type=str, required=True)
    parser.add_argument('--bam_model_path',           type=str, required=True)
    parser.add_argument('--sam_model_path',           type=str, required=True)
    parser.add_argument('--lom_model_path',           type=str, required=True)
    parser.add_argument('--input_sql_path',           type=str, required=True)
    parser.add_argument('--output_dir',               type=str, required=True)
    parser.add_argument('--base_model_path',          type=str, required=False)
    parser.add_argument('--complexity_reference_path',type=str, required=False,
                        help="Path ke dev_relabel.json (harus sejajar urutan dengan input SQL)")
    parser.add_argument('--resume_from', type=str, default="bam",
                        choices=["bam", "sam", "lom", "generator"])
    parser.add_argument('--debug', action='store_true', default=False,
                        help="Aktifkan debug output per batch (prompt + response + difficulty)")
    parser.add_argument('--debug_max_show', type=int, default=5,
                        help="Jumlah sample yang ditampilkan saat debug (default: 5)")
    return parser.parse_args()


# ──────────────────────────────────────────────
# Main Entry
# ──────────────────────────────────────────────

def main(opt):
    data_config_path = os.path.abspath(opt.data_config_path)
    bam_path         = os.path.abspath(opt.bam_model_path)
    sam_path         = os.path.abspath(opt.sam_model_path)
    lom_path         = os.path.abspath(opt.lom_model_path)
    input_sql_path   = os.path.abspath(opt.input_sql_path)
    output_dir       = os.path.abspath(opt.output_dir)

    os.makedirs(output_dir, exist_ok=True)

    # Load difficulty list (flat, index-aligned)
    difficulty_list = []
    if opt.complexity_reference_path:
        complexity_ref_path = os.path.abspath(opt.complexity_reference_path)
        difficulty_list = load_difficulty_list(complexity_ref_path)

    print("\n" + "=" * 70)
    print("PATH CONFIGURATION")
    print("=" * 70)
    print(f"Data Config       : {data_config_path}")
    print(f"BAM Model         : {bam_path}")
    print(f"SAM Model         : {sam_path}")
    print(f"LOM Model         : {lom_path}")
    print(f"Input SQL         : {input_sql_path}")
    print(f"Output Directory  : {output_dir}")
    print(f"Resume From       : {opt.resume_from}")
    print(f"Debug Mode        : {'ON (max_show=' + str(opt.debug_max_show) + ')' if opt.debug else 'OFF'}")
    if opt.complexity_reference_path:
        print(f"Complexity Ref    : {os.path.abspath(opt.complexity_reference_path)}")
    print("=" * 70 + "\n")

    print("Initializing models...")
    bam = BAM(data_config_path, bam_path, input_sql_path)
    sam = SAM(data_config_path, sam_path, input_sql_path)
    lom = LOM(data_config_path, lom_path, input_sql_path)
    print("✓ Models initialized\n")

    run_inference(
        bam, sam, lom, output_dir,
        difficulty_list=difficulty_list,
        resume_from=opt.resume_from,
        debug=opt.debug,
        debug_max_show=opt.debug_max_show
    )


if __name__ == "__main__":
    opt = parse_args()
    main(opt)