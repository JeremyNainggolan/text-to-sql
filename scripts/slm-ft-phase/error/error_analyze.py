"""
Error Pattern Analysis for BAM / SLM Model Evaluation
======================================================
Script untuk menganalisis error pattern berdasarkan output dari
bam_evaluation.py atau bam_evaluation_baseline.py.

Perubahan dari versi sebelumnya:
- Field mapping disesuaikan dengan output evaluasi (pred/gold → predicted_sql/ground_truth_sql)
- Loader baru untuk JSON array (format output bam_evaluation.py)
- Perbaikan regex _extract_where_conditions
- Perbaikan shadowing nama 'statistics'
- detect_syntax_error tidak lagi false-positive untuk SR non-pandas
- argparse pada main() supaya bisa dijalankan dari CLI

Author: Fixed version
"""

import json
import argparse
import os
import re
import statistics as stats_module  # renamed untuk menghindari shadowing
import pandas as pd
import numpy as np
from collections import Counter, defaultdict
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from dataclasses import dataclass, asdict
from enum import Enum
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ErrorCategory(Enum):
    """Enumeration untuk kategori error"""
    SCHEMA_LINKING   = "Schema Linking Error"
    LOGICAL_OPERATOR = "Logical Operator Error"
    AGGREGATION      = "Aggregation Error"
    SYNTAX           = "Syntax Error"
    FILTER_CONDITION = "Filter Condition Error"
    JOIN_ERROR       = "JOIN Error"
    CASE_HANDLING    = "CASE/WHEN Error"
    SUBQUERY         = "Subquery Error"
    TYPE_MISMATCH    = "Type Mismatch Error"
    OTHER            = "Other Error"


@dataclass
class ErrorInstance:
    """Data class untuk menyimpan informasi error individual"""
    sample_id: int
    question: str
    ground_truth_sql: str
    predicted_sql: str
    error_category: str
    error_description: str
    severity: str                    # 'critical', 'major', 'minor'
    affected_components: List[str]   # e.g. ['WHERE', 'ORDER BY']
    # Skor dari evaluasi (opsional, tersedia jika load dari eval output)
    em: float = 0.0
    f1: float = 0.0
    rougeL: float = 0.0


# ============================================================================
# DETECTOR
# ============================================================================

class ErrorDetector:
    """
    Mendeteksi dan mengkategorisasikan error pada SR/SQL predictions.
    """

    def __init__(self):
        self.errors = []
        self.error_counter = Counter()

    # ------------------------------------------------------------------
    # Public detectors
    # ------------------------------------------------------------------

    def detect_schema_linking_error(self,
                                    ground_truth: str,
                                    predicted: str,
                                    schema_columns: List[str]) -> Optional[Dict]:
        gt_columns   = self._extract_columns(ground_truth)
        pred_columns = self._extract_columns(predicted)

        missing_columns = set(gt_columns) - set(pred_columns)
        wrong_columns   = set(pred_columns) - set(gt_columns)

        if missing_columns or wrong_columns:
            return {
                'type': ErrorCategory.SCHEMA_LINKING.value,
                'missing_columns': list(missing_columns),
                'wrong_columns': list(wrong_columns),
                'severity': 'critical' if missing_columns else 'major',
                'description': f"Missing columns: {missing_columns}, Wrong columns: {wrong_columns}"
            }
        return None

    def detect_logical_operator_error(self,
                                      ground_truth: str,
                                      predicted: str) -> Optional[Dict]:
        errors = []

        # WHERE
        gt_where   = self._extract_clause(ground_truth, 'WHERE')
        pred_where = self._extract_clause(predicted, 'WHERE')
        if (gt_where and not pred_where) or (not gt_where and pred_where):
            errors.append("WHERE clause missing or unexpected")
        elif gt_where and pred_where and gt_where != pred_where:
            errors.append(f"WHERE mismatch: expected '{gt_where}', got '{pred_where}'")

        # ORDER BY
        gt_order   = self._extract_clause(ground_truth, 'ORDER BY')
        pred_order = self._extract_clause(predicted, 'ORDER BY')
        if (gt_order and not pred_order) or (not gt_order and pred_order):
            errors.append("ORDER BY clause missing or unexpected")
        elif gt_order and pred_order:
            if ('DESC' in gt_order and 'DESC' not in pred_order) or \
               ('ASC'  in gt_order and 'ASC'  not in pred_order):
                errors.append(f"ORDER BY direction mismatch: '{gt_order}' vs '{pred_order}'")
            elif gt_order != pred_order:
                errors.append(f"ORDER BY mismatch: '{gt_order}' vs '{pred_order}'")

        # GROUP BY
        gt_group   = self._extract_clause(ground_truth, 'GROUP BY')
        pred_group = self._extract_clause(predicted, 'GROUP BY')
        if (gt_group and not pred_group) or (not gt_group and pred_group):
            errors.append("GROUP BY clause missing or unexpected")

        if errors:
            return {
                'type': ErrorCategory.LOGICAL_OPERATOR.value,
                'issues': errors,
                'severity': 'critical',
                'description': '; '.join(errors)
            }
        return None

    def detect_aggregation_error(self,
                                 ground_truth: str,
                                 predicted: str) -> Optional[Dict]:
        gt_aggs   = self._extract_aggregations(ground_truth)
        pred_aggs = self._extract_aggregations(predicted)

        missing_aggs = gt_aggs - pred_aggs
        wrong_aggs   = pred_aggs - gt_aggs

        if missing_aggs or wrong_aggs:
            return {
                'type': ErrorCategory.AGGREGATION.value,
                'missing_aggregations': list(missing_aggs),
                'wrong_aggregations': list(wrong_aggs),
                'severity': 'critical',
                'description': f"Missing: {missing_aggs}, Wrong: {wrong_aggs}"
            }
        return None

    def detect_syntax_error(self, predicted: str) -> Optional[Dict]:
        """
        Deteksi syntax error.
        Catatan: SR bisa berupa pandas ATAU SQL, jadi assignment check
        hanya berlaku jika konteks pandas terdeteksi (ada 'df').
        """
        errors = []

        # Unmatched parentheses
        if predicted.count('(') != predicted.count(')'):
            errors.append(
                f"Unmatched parentheses: {predicted.count('(')} open, "
                f"{predicted.count(')')} close"
            )

        # Unmatched brackets
        if predicted.count('[') != predicted.count(']'):
            errors.append(
                f"Unmatched brackets: {predicted.count('[')} open, "
                f"{predicted.count(']')} close"
            )

        # Pandas-spesifik: jika ada referensi 'df' tapi tanpa assignment
        has_df_ref = bool(re.search(r'\bdf\b', predicted))
        has_df_assign = bool(re.search(r'df\d*\s*=', predicted))
        if has_df_ref and not has_df_assign:
            errors.append("Pandas context detected but missing variable assignment (df = ...)")

        # Empty select()
        if re.search(r'\.select\(\s*\)', predicted):
            errors.append("Empty select() — no columns specified")

        if errors:
            return {
                'type': ErrorCategory.SYNTAX.value,
                'issues': errors,
                'severity': 'critical',
                'description': '; '.join(errors)
            }
        return None

    def detect_filter_condition_error(self,
                                      ground_truth: str,
                                      predicted: str) -> Optional[Dict]:
        errors = []
        gt_conditions   = self._extract_where_conditions(ground_truth)
        pred_conditions = self._extract_where_conditions(predicted)

        for i, (gt, pred) in enumerate(zip(gt_conditions, pred_conditions)):
            if gt != pred:
                errors.append(f"Condition {i+1} mismatch: '{gt}' vs '{pred}'")

        if errors:
            return {
                'type': ErrorCategory.FILTER_CONDITION.value,
                'issues': errors,
                'severity': 'major',
                'description': '; '.join(errors)
            }
        return None

    def detect_join_error(self,
                          ground_truth: str,
                          predicted: str) -> Optional[Dict]:
        gt_joins   = self._extract_joins(ground_truth)
        pred_joins = self._extract_joins(predicted)

        if gt_joins != pred_joins:
            return {
                'type': ErrorCategory.JOIN_ERROR.value,
                'expected_joins': gt_joins,
                'predicted_joins': pred_joins,
                'severity': 'critical',
                'description': f"JOIN mismatch: expected {gt_joins}, got {pred_joins}"
            }
        return None

    def detect_case_error(self,
                          ground_truth: str,
                          predicted: str) -> Optional[Dict]:
        gt_cases   = bool(re.search(r'CASE\s+WHEN', ground_truth, re.IGNORECASE))
        pred_cases = bool(re.search(r'CASE\s+WHEN', predicted,    re.IGNORECASE))

        if gt_cases != pred_cases:
            return {
                'type': ErrorCategory.CASE_HANDLING.value,
                'severity': 'major',
                'description': "CASE statement missing or unexpected"
            }
        return None

    def detect_subquery_error(self,
                              ground_truth: str,
                              predicted: str) -> Optional[Dict]:
        gt_n   = ground_truth.upper().count('SELECT') - 1
        pred_n = predicted.upper().count('SELECT') - 1

        if gt_n != pred_n:
            return {
                'type': ErrorCategory.SUBQUERY.value,
                'expected_subqueries': gt_n,
                'predicted_subqueries': pred_n,
                'severity': 'critical',
                'description': f"Subquery count mismatch: expected {gt_n}, got {pred_n}"
            }
        return None

    # ------------------------------------------------------------------
    # Helper / private
    # ------------------------------------------------------------------

    def _extract_columns(self, sql: str) -> List[str]:
        columns = re.findall(r'\b(\w+\.\w+|\w+)\b', sql)
        return list(set(columns))

    def _extract_clause(self, sql: str, clause: str) -> Optional[str]:
        pattern = rf'{re.escape(clause)}\s+(.+?)(?:LIMIT|GROUP\s+BY|ORDER\s+BY|HAVING|$)'
        match = re.search(pattern, sql, re.IGNORECASE | re.DOTALL)
        return match.group(1).strip() if match else None

    def _extract_aggregations(self, sql: str) -> set:
        aggs = re.findall(r'\b(COUNT|SUM|AVG|MAX|MIN|GROUP_CONCAT)\b', sql, re.IGNORECASE)
        return set(a.upper() for a in aggs)

    def _extract_where_conditions(self, sql: str) -> List[str]:
        """
        Extract kondisi di dalam WHERE clause.
        BUG FIX: regex sebelumnya [^AND|OR] salah (character class, bukan alternation).
        Sekarang menggunakan split berbasis kata kunci AND/OR.
        """
        pattern = r'WHERE\s+(.+?)(?:GROUP\s+BY|ORDER\s+BY|LIMIT|HAVING|$)'
        match = re.search(pattern, sql, re.IGNORECASE | re.DOTALL)
        if match:
            raw = match.group(1).strip()
            # Split berdasarkan AND / OR sebagai pembatas kondisi
            conditions = re.split(r'\bAND\b|\bOR\b', raw, flags=re.IGNORECASE)
            return [c.strip() for c in conditions if c.strip()]
        return []

    def _extract_joins(self, sql: str) -> List[str]:
        joins = re.findall(
            r'((?:INNER|LEFT|RIGHT|FULL|CROSS)?\s*JOIN\s+\w+)',
            sql, re.IGNORECASE
        )
        return [j.strip().upper() for j in joins]

    def _extract_affected_components(self, error: Dict) -> List[str]:
        desc = error.get('description', '').upper()
        components = []
        for kw, label in [
            ('SELECT', 'SELECT'),
            ('WHERE',  'WHERE'),
            ('ORDER',  'ORDER BY'),
            ('GROUP',  'GROUP BY'),
            ('JOIN',   'JOIN'),
        ]:
            if kw in desc:
                components.append(label)
        if 'AGGREGATE' in desc or any(a in desc for a in ['COUNT', 'SUM', 'AVG', 'MAX', 'MIN']):
            components.append('AGGREGATION')
        return components if components else ['UNKNOWN']

    def analyze_sample(self,
                       sample_id: int,
                       question: str,
                       ground_truth: str,
                       predicted: str,
                       schema_columns: Optional[List[str]] = None,
                       em: float = 0.0,
                       f1: float = 0.0,
                       rougeL: float = 0.0) -> Optional[ErrorInstance]:
        """
        Analisis satu sample — jalankan semua detektor, kembalikan ErrorInstance
        jika ada error yang terdeteksi (atau EM = 0).
        """
        detections = []

        for detector_fn, args in [
            (self.detect_schema_linking_error, (ground_truth, predicted, schema_columns or [])),
            (self.detect_logical_operator_error, (ground_truth, predicted)),
            (self.detect_aggregation_error, (ground_truth, predicted)),
            (self.detect_syntax_error, (predicted,)),
            (self.detect_filter_condition_error, (ground_truth, predicted)),
            (self.detect_join_error, (ground_truth, predicted)),
            (self.detect_case_error, (ground_truth, predicted)),
            (self.detect_subquery_error, (ground_truth, predicted)),
        ]:
            result = detector_fn(*args)
            if result:
                detections.append(result)

        if detections:
            primary = detections[0]
            return ErrorInstance(
                sample_id=sample_id,
                question=question,
                ground_truth_sql=ground_truth,
                predicted_sql=predicted,
                error_category=primary['type'],
                error_description=primary['description'],
                severity=primary.get('severity', 'major'),
                affected_components=self._extract_affected_components(primary),
                em=em,
                f1=f1,
                rougeL=rougeL,
            )

        # Jika tidak ada pola error spesifik, tapi EM = 0, tandai sebagai Other
        if em == 0.0 and (ground_truth.strip() or predicted.strip()):
            return ErrorInstance(
                sample_id=sample_id,
                question=question,
                ground_truth_sql=ground_truth,
                predicted_sql=predicted,
                error_category=ErrorCategory.OTHER.value,
                error_description="Prediction differs from gold but no specific pattern matched",
                severity='minor',
                affected_components=['UNKNOWN'],
                em=em,
                f1=f1,
                rougeL=rougeL,
            )

        return None


# ============================================================================
# ANALYZER
# ============================================================================

class ErrorPatternAnalyzer:
    """
    Main class untuk analisis error pattern secara menyeluruh.
    """

    def __init__(self):
        self.detector = ErrorDetector()
        self.error_instances: List[ErrorInstance] = []
        self._statistics: Dict = {}  # renamed, hindari shadowing modul 'statistics'

    def analyze_predictions(self, dev_samples: List[Dict]) -> pd.DataFrame:
        """
        Analisis predictions.

        Mendukung dua format input:
        a) Output dari bam_evaluation.py / bam_evaluation_baseline.py:
           {'id': int, 'pred': str, 'gold': str, 'em': float, 'f1': float, 'rougeL': float}

        b) Format generik:
           {'id': int, 'question': str, 'ground_truth_sql': str, 'predicted_sql': str,
            'schema': List[str]}
        """
        logger.info(f"Analyzing {len(dev_samples)} samples...")

        errors_found = 0
        for sample in dev_samples:
            # --- Field mapping ---
            # Format (a): gunakan 'pred'/'gold'; format (b): gunakan 'predicted_sql'/'ground_truth_sql'
            predicted    = sample.get('pred', sample.get('predicted_sql', ''))
            ground_truth = sample.get('gold', sample.get('ground_truth_sql', ''))
            question     = sample.get('question', '')
            em           = float(sample.get('em', 0.0))
            f1           = float(sample.get('f1', 0.0))
            rougeL       = float(sample.get('rougeL', 0.0))

            # Hanya analisis sample yang salah (EM < 1.0)
            if em >= 1.0:
                continue

            error = self.detector.analyze_sample(
                sample_id=sample.get('id', 0),
                question=question,
                ground_truth=ground_truth,
                predicted=predicted,
                schema_columns=sample.get('schema', []),
                em=em,
                f1=f1,
                rougeL=rougeL,
            )

            if error:
                self.error_instances.append(error)
                errors_found += 1

        logger.info(f"Total errors found: {errors_found}")

        if self.error_instances:
            return pd.DataFrame([asdict(e) for e in self.error_instances])
        else:
            logger.warning("No errors detected in predictions")
            return pd.DataFrame()

    def generate_statistics(self, error_df: pd.DataFrame) -> Dict:
        """Generate statistik ringkas dari error data."""
        if error_df.empty:
            logger.warning("No error data to analyze")
            return {}

        total_samples = len(error_df)
        category_counts = error_df['error_category'].value_counts()
        category_pct    = (category_counts / total_samples * 100).round(2)
        severity_counts = error_df['severity'].value_counts()

        all_components = []
        for comps in error_df['affected_components']:
            all_components.extend(comps)
        component_counts = Counter(all_components)

        # Severity per category — konversi tuple key menjadi nested dict
        # Contoh: {('Schema Linking Error', 'critical'): 5} → {'Schema Linking Error': {'critical': 5}}
        severity_per_category_nested: Dict = {}
        for (cat, sev), count in error_df.groupby('error_category')['severity'].value_counts().items():
            severity_per_category_nested.setdefault(cat, {})[sev] = int(count)

        # Metric summary (avg F1, avg rougeL per error category)
        metric_summary = {}
        for cat, grp in error_df.groupby('error_category'):
            metric_summary[cat] = {
                'avg_f1':     round(float(grp['f1'].mean()), 4),
                'avg_rougeL': round(float(grp['rougeL'].mean()), 4),
                'count':      len(grp),
            }

        self._statistics = {
            'total_errors': total_samples,
            'error_distribution': dict(zip(category_counts.index.tolist(), category_counts.values.tolist())),
            'error_percentage': dict(zip(category_pct.index.tolist(), category_pct.values.tolist())),
            'severity_distribution': {k: int(v) for k, v in severity_counts.items()},
            'affected_components': {k: int(v) for k, v in component_counts.items()},
            'severity_per_category': severity_per_category_nested,
            'metric_summary_per_category': metric_summary,
        }

        return self._statistics

    def print_report(self, error_df: pd.DataFrame, statistics: Dict):
        """Print detailed report ke stdout."""
        print("\n" + "=" * 80)
        print("ERROR PATTERN ANALYSIS REPORT".center(80))
        print("=" * 80 + "\n")
        print(f"{'Total Errors Detected:':<40} {statistics.get('total_errors', 0)}\n")

        print("ERROR CATEGORY DISTRIBUTION:")
        print("-" * 80)
        print(f"{'Category':<42} {'Count':<10} {'Pct':>8}   {'Avg F1':>8}   {'Avg ROUGE-L':>12}")
        print("-" * 80)
        metric_sum = statistics.get('metric_summary_per_category', {})
        for cat, cnt in statistics.get('error_distribution', {}).items():
            pct  = statistics['error_percentage'].get(cat, 0)
            msum = metric_sum.get(cat, {})
            avg_f1    = msum.get('avg_f1', 0.0)
            avg_rouge = msum.get('avg_rougeL', 0.0)
            print(f"{cat:<42} {cnt:<10} {pct:>7.2f}%   {avg_f1:>8.4f}   {avg_rouge:>12.4f}")

        print("\n" + "=" * 80)
        print("SEVERITY DISTRIBUTION:")
        print("-" * 80)
        total = sum(statistics.get('severity_distribution', {}).values())
        for severity, count in statistics.get('severity_distribution', {}).items():
            pct = count / total * 100 if total > 0 else 0
            print(f"{severity:<40} {count:<15} {pct:.2f}%")

        print("\n" + "=" * 80)
        print("TOP AFFECTED COMPONENTS:")
        print("-" * 80)
        for comp, cnt in sorted(
            statistics.get('affected_components', {}).items(),
            key=lambda x: x[1], reverse=True
        ):
            print(f"{comp:<40} {cnt:<15}")

        print("\n" + "=" * 80 + "\n")

    def export_to_csv(self, error_df: pd.DataFrame, output_path: str):
        error_df.to_csv(output_path, index=False)
        logger.info(f"Error data exported to: {output_path}")

    def export_statistics_to_json(self, statistics: Dict, output_path: str):
        with open(output_path, 'w') as f:
            json.dump(statistics, f, indent=2, default=str)
        logger.info(f"Statistics exported to: {output_path}")

    def create_visualizations(self, error_df: pd.DataFrame, output_dir: str):
        if error_df.empty:
            logger.warning("No data to visualize")
            return

        os.makedirs(output_dir, exist_ok=True)
        sns.set_style("whitegrid")

        # 1. Error Category Distribution
        fig, ax = plt.subplots(figsize=(13, 6))
        category_counts = error_df['error_category'].value_counts()
        colors = sns.color_palette("husl", len(category_counts))
        bars = ax.bar(range(len(category_counts)), category_counts.values, color=colors)
        ax.set_xticks(range(len(category_counts)))
        ax.set_xticklabels(category_counts.index, rotation=40, ha='right', fontsize=9)
        ax.set_ylabel('Frequency', fontweight='bold')
        ax.set_title('Error Category Distribution', fontsize=14, fontweight='bold')
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., h, f'{int(h)}',
                    ha='center', va='bottom', fontsize=9)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/01_error_category_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved: 01_error_category_distribution.png")

        # 2. Severity Distribution
        fig, ax = plt.subplots(figsize=(8, 6))
        severity_counts = error_df['severity'].value_counts()
        colors_sev = {'critical': '#ff6b6b', 'major': '#ffa94d', 'minor': '#51cf66'}
        colors = [colors_sev.get(s, '#95a5a6') for s in severity_counts.index]
        ax.pie(severity_counts.values, labels=severity_counts.index,
               autopct='%1.1f%%', colors=colors, startangle=90,
               textprops={'fontsize': 12, 'fontweight': 'bold'})
        ax.set_title('Severity Distribution', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/02_severity_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved: 02_severity_distribution.png")

        # 3. Top Affected Components
        all_comps = []
        for comps in error_df['affected_components']:
            all_comps.extend(comps)
        comp_counts = dict(sorted(Counter(all_comps).items(), key=lambda x: x[1], reverse=True))
        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.barh(list(comp_counts.keys()), list(comp_counts.values()),
                       color=sns.color_palette("viridis", len(comp_counts)))
        ax.set_xlabel('Frequency', fontweight='bold')
        ax.set_title('Top Affected SQL Components', fontsize=14, fontweight='bold')
        for bar in bars:
            w = bar.get_width()
            ax.text(w, bar.get_y() + bar.get_height() / 2., f'{int(w)}',
                    ha='left', va='center', fontsize=9, fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/03_affected_components.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved: 03_affected_components.png")

        # 4. Heatmap Category vs Severity
        pivot_data = error_df.pivot_table(
            index='error_category', columns='severity',
            values='sample_id', aggfunc='count', fill_value=0
        )
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.heatmap(pivot_data, annot=True, fmt='d', cmap='YlOrRd',
                    cbar_kws={'label': 'Count'}, ax=ax, linewidths=0.5)
        ax.set_title('Error Category vs Severity', fontsize=14, fontweight='bold')
        ax.set_ylabel('Error Category', fontweight='bold')
        ax.set_xlabel('Severity Level', fontweight='bold')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/04_category_vs_severity_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved: 04_category_vs_severity_heatmap.png")

        # 5. Avg F1 per Error Category
        metric_df = error_df.groupby('error_category')[['f1', 'rougeL']].mean().sort_values('f1')
        fig, ax = plt.subplots(figsize=(12, 6))
        x = range(len(metric_df))
        ax.bar([i - 0.2 for i in x], metric_df['f1'],    width=0.35, label='Avg F1',     color='#4c72b0')
        ax.bar([i + 0.2 for i in x], metric_df['rougeL'], width=0.35, label='Avg ROUGE-L', color='#dd8452')
        ax.set_xticks(list(x))
        ax.set_xticklabels(metric_df.index, rotation=40, ha='right', fontsize=9)
        ax.set_ylabel('Score', fontweight='bold')
        ax.set_title('Average F1 & ROUGE-L per Error Category', fontsize=14, fontweight='bold')
        ax.legend()
        plt.tight_layout()
        plt.savefig(f'{output_dir}/05_metrics_per_error_category.png', dpi=300, bbox_inches='tight')
        plt.close()
        logger.info("Saved: 05_metrics_per_error_category.png")

        print(f"\n✅ All visualizations saved to: {output_dir}/")


# ============================================================================
# DATA LOADERS
# ============================================================================

def load_from_bam_evaluation_json(filepath: str) -> List[Dict]:
    """
    Load dari output bam_evaluation.py / bam_evaluation_baseline.py.

    Format file (JSON):
    {
        "summary": {...},
        "details": [
            {"id": 0, "pred": "...", "gold": "...", "em": 0.0, "f1": 0.5, "rougeL": 0.3},
            ...
        ]
    }

    Return: list of detail dicts (langsung bisa dipakai oleh analyze_predictions).
    """
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)

        # Bisa berupa dict dengan key 'details', atau langsung list
        if isinstance(data, dict):
            samples = data.get('details', [])
        elif isinstance(data, list):
            samples = data
        else:
            logger.error("Unexpected JSON structure")
            return []

        logger.info(f"Loaded {len(samples)} samples from {filepath}")
        return samples
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}")
    return []


def load_from_jsonl(filepath: str) -> List[Dict]:
    """Load dari JSONL file (satu JSON object per baris)."""
    samples = []
    try:
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        logger.info(f"Loaded {len(samples)} samples from {filepath}")
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
    except json.JSONDecodeError as e:
        logger.error(f"JSON decode error: {e}")
    return samples


def load_from_csv(filepath: str) -> List[Dict]:
    """Load dari CSV file."""
    try:
        df = pd.read_csv(filepath)
        samples = df.to_dict('records')
        logger.info(f"Loaded {len(samples)} samples from {filepath}")
        return samples
    except Exception as e:
        logger.error(f"Error loading CSV: {e}")
    return []


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Error Pattern Analysis untuk output BAM Evaluation"
    )
    parser.add_argument(
        "--input", type=str,
        default="evaluation/bam_baseline_evaluation.json",
        help="Path ke file hasil evaluasi (JSON dari bam_evaluation*.py, JSONL, atau CSV)"
    )
    parser.add_argument(
        "--format", type=str, choices=["json", "jsonl", "csv"],
        default="json",
        help="Format file input: 'json' (default), 'jsonl', 'csv'"
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="error_analysis_results",
        help="Direktori untuk menyimpan hasil analisis"
    )
    parser.add_argument(
        "--no_viz", action="store_true",
        help="Skip pembuatan visualisasi"
    )

    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    # Load data
    loader_map = {
        "json": load_from_bam_evaluation_json,
        "jsonl":    load_from_jsonl,
        "csv":      load_from_csv,
    }
    dev_samples = loader_map[args.format](args.input)

    if not dev_samples:
        logger.error("No samples loaded. Periksa path dan format file input.")
        return

    # Analyze
    analyzer  = ErrorPatternAnalyzer()
    error_df  = analyzer.analyze_predictions(dev_samples)
    statistics = analyzer.generate_statistics(error_df)

    # Report
    analyzer.print_report(error_df, statistics)

    # Export
    if not error_df.empty:
        analyzer.export_to_csv(error_df, f'{args.output_dir}/error_instances.csv')
        analyzer.export_statistics_to_json(statistics, f'{args.output_dir}/error_statistics.json')

        if not args.no_viz:
            analyzer.create_visualizations(error_df, f'{args.output_dir}/visualizations')

        # Sample 5 error pertama
        print("\nSAMPLE ERROR DETAILS (First 5):")
        print("-" * 80)
        for _, row in error_df.head(5).iterrows():
            q = row['question'][:80] + '...' if len(row.get('question', '')) > 80 else row.get('question', '(no question)')
            print(f"\n[Sample ID: {row['sample_id']}]")
            print(f"Question   : {q}")
            print(f"Error      : {row['error_category']}")
            print(f"Description: {row['error_description']}")
            print(f"Severity   : {row['severity']}")
            print(f"Components : {', '.join(row['affected_components'])}")
            print(f"F1 / ROUGE : {row['f1']:.4f} / {row['rougeL']:.4f}")
            print("-" * 80)

    logger.info(f"✅ Analysis complete! Results saved to {args.output_dir}/")


if __name__ == "__main__":
    main()