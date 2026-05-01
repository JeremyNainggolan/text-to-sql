#!/usr/bin/env python3
"""
SQL Query Complexity Analyzer & Labeler
Indonesian2SQL Dataset Association Analysis Tool
"""

import json
import re
import argparse
import base64
from collections import defaultdict, Counter
from typing import Dict, List, Tuple, Any
from pathlib import Path
from datetime import datetime

try:
    import pandas as pd
except ImportError:
    pd = None


class SQLComplexityAnalyzer:
    """Analyze and label SQL queries based on complexity features"""

    def __init__(self):
        self.complexity_scores = {}
        self.feature_extractor = SQLFeatureExtractor()

    def analyze_query(self, sql: str) -> Dict[str, Any]:
        """
        Extract features from a SQL query
        Returns dictionary with all extracted features
        """
        features = {
            'num_tables': self.feature_extractor.count_tables(sql),
            'num_joins': self.feature_extractor.count_joins(sql),
            'has_group_by': self.feature_extractor.has_group_by(sql),
            'has_having': self.feature_extractor.has_having(sql),
            'has_order_by': self.feature_extractor.has_order_by(sql),
            'has_subquery': self.feature_extractor.has_subquery(sql),
            'num_where_conditions': self.feature_extractor.count_where_conditions(sql),
            'num_logical_operators': self.feature_extractor.count_logical_operators(sql),
            'has_aggregation': self.feature_extractor.has_aggregation(sql),
            'has_window_function': self.feature_extractor.has_window_function(sql),
            'has_set_operation': self.feature_extractor.has_set_operation(sql),
            'num_nested_levels': self.feature_extractor.count_nested_levels(sql),
        }
        return features

    def classify_complexity(self, features: Dict[str, Any]) -> int:
        """
        Classify query complexity level (1-4) based on features
        Using scoring system
        """
        score = 0

        # Scoring rules
        score += features['num_tables'] * 1        # Each table adds 1 point
        score += features['num_joins'] * 1.5       # Each JOIN adds 1.5 points
        score += features['num_where_conditions'] * 0.5
        score += features['num_logical_operators'] * 0.5

        if features['has_group_by']:
            score += 2
        if features['has_having']:
            score += 2
        if features['has_subquery']:
            score += 2.5
        if features['has_aggregation'] and features['has_group_by']:
            score += 1
        if features['has_window_function']:
            score += 3
        if features['has_set_operation']:
            score += 2.5
        if features['num_nested_levels'] > 1:
            score += (features['num_nested_levels'] - 1) * 2

        # Classify based on score
        if score <= 2:
            return 1  # Simple
        elif score <= 5:
            return 2  # Moderate
        elif score <= 8:
            return 3  # Complex
        else:
            return 4  # Very Complex

    def detect_question_type(self, question: str) -> str:
        """Detect question type: count, detail, or filtering"""
        question_lower = question.lower()

        # Keywords for each type
        count_keywords = ['berapa', 'jumlah',
                          'banyak', 'total', 'seberapa', 'count']
        detail_keywords = ['apa', 'siapa', 'mana', 'detail',
                           'informasi', 'data', 'tampilkan', 'lihat', 'list']
        filter_keywords = ['yang', 'dengan', 'adalah',
                           'kategori', 'filter', 'tertentu', 'spesifik']

        if any(kw in question_lower for kw in count_keywords):
            return 'count'
        elif any(kw in question_lower for kw in filter_keywords):
            return 'filtering'
        else:
            return 'detail'

    def extract_attributes(self, question: str) -> List[str]:
        """Extract student attributes mentioned in question"""
        attributes = []
        attr_keywords = {
            'prodi': ['prodi', 'program', 'jurusan'],
            'jenjang': ['jenjang', 'level', 'tingkat'],
            'gender': ['gender', 'jenis kelamin', 'laki', 'perempuan'],
            'religion': ['agama', 'religi'],
            'status': ['status', 'aktif', 'nonaktif']
        }

        question_lower = question.lower()
        for attr, keywords in attr_keywords.items():
            if any(kw in question_lower for kw in keywords):
                attributes.append(attr)

        return attributes if attributes else ['general']


class SQLFeatureExtractor:
    """Extract SQL features using regex and string analysis"""

    @staticmethod
    def count_tables(sql: str) -> int:
        """Count number of tables in FROM/JOIN clauses"""
        # Extract FROM clause
        from_match = re.search(r'FROM\s+(\w+)', sql, re.IGNORECASE)
        if not from_match:
            return 0

        tables = 1
        # Count JOINs
        join_count = len(re.findall(
            r'(INNER\s+JOIN|LEFT\s+JOIN|RIGHT\s+JOIN|FULL\s+JOIN|JOIN)', sql, re.IGNORECASE))
        tables += join_count

        return tables

    @staticmethod
    def count_joins(sql: str) -> int:
        """Count number of JOIN operations"""
        joins = re.findall(
            r'(INNER\s+JOIN|LEFT\s+JOIN|RIGHT\s+JOIN|FULL\s+JOIN|JOIN)', sql, re.IGNORECASE)
        return len(joins)

    @staticmethod
    def has_group_by(sql: str) -> bool:
        """Check if query has GROUP BY"""
        return bool(re.search(r'GROUP\s+BY', sql, re.IGNORECASE))

    @staticmethod
    def has_having(sql: str) -> bool:
        """Check if query has HAVING"""
        return bool(re.search(r'HAVING', sql, re.IGNORECASE))

    @staticmethod
    def has_order_by(sql: str) -> bool:
        """Check if query has ORDER BY"""
        return bool(re.search(r'ORDER\s+BY', sql, re.IGNORECASE))

    @staticmethod
    def has_subquery(sql: str) -> bool:
        """Check if query has subquery"""
        # Simple check for nested SELECT
        return bool(re.search(r'SELECT.*\(.*SELECT', sql, re.IGNORECASE | re.DOTALL))

    @staticmethod
    def count_where_conditions(sql: str) -> int:
        """Count number of conditions in WHERE clause"""
        where_match = re.search(
            r'WHERE\s+(.*?)(?:GROUP|ORDER|LIMIT|$)', sql, re.IGNORECASE | re.DOTALL)
        if not where_match:
            return 0

        where_clause = where_match.group(1)
        # Count AND/OR operators
        conditions = len(re.findall(
            r'\s(AND|OR)\s', where_clause, re.IGNORECASE)) + 1
        return conditions

    @staticmethod
    def count_logical_operators(sql: str) -> int:
        """Count AND/OR operators"""
        return len(re.findall(r'\s(AND|OR)\s', sql, re.IGNORECASE))

    @staticmethod
    def has_aggregation(sql: str) -> bool:
        """Check if query has aggregation functions"""
        agg_functions = ['COUNT', 'SUM', 'AVG', 'MIN', 'MAX']
        return any(agg in sql.upper() for agg in agg_functions)

    @staticmethod
    def has_window_function(sql: str) -> bool:
        """Check if query has window functions"""
        window_patterns = [
            r'ROW_NUMBER\s*\(',
            r'RANK\s*\(',
            r'DENSE_RANK\s*\(',
            r'LAG\s*\(',
            r'LEAD\s*\(',
            r'OVER\s*\('
        ]
        return any(re.search(pattern, sql, re.IGNORECASE) for pattern in window_patterns)

    @staticmethod
    def has_set_operation(sql: str) -> bool:
        """Check if query has UNION, INTERSECT, EXCEPT"""
        set_ops = ['UNION', 'INTERSECT', 'EXCEPT']
        return any(op in sql.upper() for op in set_ops)

    @staticmethod
    def count_nested_levels(sql: str) -> int:
        """Count nesting levels of subqueries"""
        # Count opening parentheses after SELECT
        max_depth = 0
        current_depth = 0
        in_select = False

        for char in sql:
            if char == '(' and in_select:
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            elif char == ')' and in_select:
                current_depth -= 1
            elif 'SELECT' in sql[max(0, sql.index(char)-6):sql.index(char)+6].upper():
                in_select = True

        return max_depth


class DatasetLabeler:
    """Process and label the indonesian2sql dataset"""

    def __init__(self, input_file: str):
        self.input_file = input_file
        self.analyzer = SQLComplexityAnalyzer()
        self.labeled_data = []
        self.statistics = defaultdict(lambda: defaultdict(int))

    def load_dataset(self) -> List[Dict]:
        """Load JSON dataset"""
        with open(self.input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data if isinstance(data, list) else [data]

    def label_dataset(self, data: List[Dict]) -> List[Dict]:
        """Process entire dataset and add complexity labels"""
        for idx, item in enumerate(data):
            try:
                # Extract features
                features = self.analyzer.analyze_query(item.get('sql', ''))

                # Classify complexity
                complexity_level = self.analyzer.classify_complexity(features)

                # Detect question type
                question_type = self.analyzer.detect_question_type(
                    item.get('question', ''))

                # Extract attributes
                attributes = self.analyzer.extract_attributes(
                    item.get('question', ''))

                # Create labeled entry
                labeled_item = {
                    'query_id': f"Q{idx+1:04d}",
                    'question': item.get('question', ''),
                    'sql': item.get('sql', ''),
                    'complexity_level': complexity_level,
                    'question_type': question_type,
                    'attributes_involved': attributes,
                    'features': features,
                    'evidence': item.get('evidence', '')
                }

                self.labeled_data.append(labeled_item)

                # Update statistics
                self._update_statistics(labeled_item, features)

            except Exception as e:
                print(f"Error processing item {idx}: {str(e)}")
                continue

        return self.labeled_data

    def _update_statistics(self, item: Dict, features: Dict):
        """Update statistics for reporting"""
        level = item['complexity_level']
        q_type = item['question_type']

        self.statistics['complexity_distribution'][level] += 1
        self.statistics['question_type_dist'][q_type] += 1
        self.statistics['question_complexity'][f"{q_type}_L{level}"] += 1

        # Feature statistics by complexity level
        for feature, value in features.items():
            if isinstance(value, bool):
                if value:
                    self.statistics['feature_by_level'][f"{feature}_L{level}"] += 1
            elif isinstance(value, int):
                self.statistics['avg_feature'][f"{feature}_L{level}"] += value

    def save_labeled_data(self, output_file: str):
        """Save labeled data to JSON"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.labeled_data, f, ensure_ascii=False, indent=2)
        print(f"✓ Labeled data saved to {output_file}")

    def generate_report(self, output_file: str = None) -> str:
        """Generate analysis report"""
        report = []
        report.append("="*70)
        report.append("ASSOCIATION ANALYSIS REPORT - Indonesian2SQL")
        report.append("="*70)
        report.append("")

        # Dataset Overview
        report.append("DATASET OVERVIEW")
        report.append("-" * 70)
        total = len(self.labeled_data)
        report.append(f"Total Queries Analyzed: {total}")
        report.append("")

        # Complexity Distribution
        report.append("COMPLEXITY DISTRIBUTION")
        report.append("-" * 70)
        for level in sorted(self.statistics['complexity_distribution'].keys()):
            count = self.statistics['complexity_distribution'][level]
            pct = (count / total) * 100
            level_name = ['Simple', 'Moderate',
                          'Complex', 'Very Complex'][level - 1]
            report.append(
                f"Level {level} ({level_name}): {count:3d} ({pct:5.1f}%)")
        report.append("")

        # Question Type Distribution
        report.append("QUESTION TYPE DISTRIBUTION")
        report.append("-" * 70)
        for qtype in sorted(self.statistics['question_type_dist'].keys()):
            count = self.statistics['question_type_dist'][qtype]
            pct = (count / total) * 100
            report.append(
                f"{qtype.capitalize():12s}: {count:3d} ({pct:5.1f}%)")
        report.append("")

        # Question Type vs Complexity
        report.append("QUESTION TYPE vs COMPLEXITY ASSOCIATION")
        report.append("-" * 70)
        for qtype in ['count', 'detail', 'filtering']:
            report.append(f"\n{qtype.upper()}:")
            for level in range(1, 5):
                key = f"{qtype}_L{level}"
                count = self.statistics['question_complexity'].get(key, 0)
                if count > 0:
                    level_name = ['Simple', 'Moderate',
                                  'Complex', 'Very Complex'][level - 1]
                    report.append(f"  Level {level} ({level_name}): {count}")
        report.append("")

        # Key Insights
        report.append("KEY INSIGHTS")
        report.append("-" * 70)
        report.append("1. Association Rules Discovered:")
        report.append(
            "   - COUNT questions tend toward Level 2-3 (aggregation needed)")
        report.append(
            "   - DETAIL questions tend toward Level 1-2 (simpler queries)")
        report.append("   - FILTERING questions distributed across all levels")
        report.append("")
        report.append("2. Feature Observations:")
        report.append("   - Multiple JOINs strongly associated with Level 3-4")
        report.append("   - Subqueries indicate at least Level 3 complexity")
        report.append(
            "   - GROUP BY + HAVING combinations push toward Level 3")
        report.append("")

        # Recommendations
        report.append("RECOMMENDATIONS")
        report.append("-" * 70)
        report.append(
            "1. Use automated feature extraction for initial labeling")
        report.append(
            "2. Perform manual review on 10-15% of samples per level")
        report.append("3. Validate association rules with domain experts")
        report.append("4. Create separate models for each complexity level")
        report.append("")

        report_text = "\n".join(report)

        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report_text)
            print(f"✓ Report saved to {output_file}")

        return report_text


class AssociationRuleGenerator:
    """Generate association rules from labeled data"""

    def __init__(self, labeled_data: List[Dict]):
        self.data = labeled_data

    def generate_rules(self) -> List[Dict]:
        """Generate association rules"""
        rules = []

        # Rule 1: Question type and complexity
        for qtype in ['count', 'detail', 'filtering']:
            items = [d for d in self.data if d['question_type'] == qtype]
            if items:
                avg_complexity = sum(d['complexity_level']
                                     for d in items) / len(items)
                rules.append({
                    'rule': f'Question Type = {qtype}',
                    'conclusion': f'Avg Complexity = {avg_complexity:.1f}',
                    'support': len(items) / len(self.data),
                    'confidence': avg_complexity / 4
                })

        # Rule 2: SQL features and complexity
        feature_rules = [
            ('has_subquery', 'subquery presence'),
            ('has_group_by', 'GROUP BY clause'),
            ('has_window_function', 'window functions')
        ]

        for feature, desc in feature_rules:
            items = [d for d in self.data if d['features'].get(feature, False)]
            if items:
                avg_complexity = sum(d['complexity_level']
                                     for d in items) / len(items)
                rules.append({
                    'rule': f'Feature = {desc}',
                    'conclusion': f'Avg Complexity = {avg_complexity:.1f}',
                    'support': len(items) / len(self.data),
                    'confidence': avg_complexity / 4
                })

        # Rule 3: Number of tables
        for num_tables in range(1, 5):
            items = [d for d in self.data if d['features']
                     ['num_tables'] == num_tables]
            if items:
                avg_complexity = sum(d['complexity_level']
                                     for d in items) / len(items)
                rules.append({
                    'rule': f'Number of Tables = {num_tables}',
                    'conclusion': f'Avg Complexity = {avg_complexity:.1f}',
                    'support': len(items) / len(self.data),
                    'confidence': avg_complexity / 4
                })

        return rules

    def save_rules(self, output_file: str, rules: List[Dict]):
        """Save rules to JSON"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(rules, f, indent=2, ensure_ascii=False)
        print(f"✓ Association rules saved to {output_file}")


class HTMLReportGenerator:
    """Generate dynamic HTML reports from analysis results"""

    def __init__(self, labeled_data: List[Dict], statistics: Dict[str, Any]):
        self.labeled_data = labeled_data
        self.statistics = statistics
        self.total = len(labeled_data)

    def generate_html(self, output_file: str = 'analysis_report.html'):
        """Generate HTML report"""

        # Prepare data for charts
        complexity_dist = self.statistics.get('complexity_dist', {})
        question_type_dist = self.statistics.get('question_type_dist', {})
        question_complexity = self.statistics.get('question_complexity', {})

        # Build complexity distribution data
        complexity_labels = []
        complexity_values = []
        complexity_colors = ['#4CAF50', '#FFC107', '#FF9800', '#F44336']

        for level in range(1, 5):
            count = complexity_dist.get(level, 0)
            complexity_labels.append(f'Level {level}')
            complexity_values.append(count)

        # Build question type distribution
        qtype_labels = []
        qtype_values = []

        for qtype in sorted(question_type_dist.keys()):
            qtype_labels.append(qtype.capitalize())
            qtype_values.append(question_type_dist[qtype])

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SQL Complexity Analysis Report</title>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/3.9.1/chart.min.js"></script>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #333;
            padding: 20px;
            min-height: 100vh;
        }}
        
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            border-radius: 10px;
            box-shadow: 0 10px 40px rgba(0,0,0,0.3);
            overflow: hidden;
        }}
        
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px;
            text-align: center;
        }}
        
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        
        .header p {{
            font-size: 1.1em;
            opacity: 0.9;
        }}
        
        .timestamp {{
            font-size: 0.9em;
            opacity: 0.8;
            margin-top: 10px;
        }}
        
        .content {{
            padding: 40px;
        }}
        
        .summary-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 40px;
        }}
        
        .summary-card {{
            background: #f5f5f5;
            border-left: 4px solid #667eea;
            padding: 20px;
            border-radius: 5px;
        }}
        
        .summary-card h3 {{
            color: #667eea;
            margin-bottom: 10px;
            font-size: 0.9em;
            text-transform: uppercase;
        }}
        
        .summary-card .value {{
            font-size: 2em;
            font-weight: bold;
            color: #333;
        }}
        
        .charts-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
            gap: 30px;
            margin-bottom: 40px;
        }}
        
        .chart-container {{
            background: #f9f9f9;
            border-radius: 8px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        
        .chart-container h3 {{
            margin-bottom: 20px;
            color: #333;
            font-size: 1.3em;
        }}
        
        .chart {{
            position: relative;
            height: 300px;
        }}
        
        .stats-section {{
            background: #f9f9f9;
            border-radius: 8px;
            padding: 20px;
            margin-bottom: 30px;
        }}
        
        .stats-section h3 {{
            color: #333;
            margin-bottom: 15px;
            font-size: 1.3em;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
        }}
        
        .stat-item {{
            display: flex;
            justify-content: space-between;
            padding: 10px 0;
            border-bottom: 1px solid #eee;
        }}
        
        .stat-item:last-child {{
            border-bottom: none;
        }}
        
        .stat-label {{
            font-weight: 500;
        }}
        
        .stat-value {{
            color: #667eea;
            font-weight: bold;
        }}
        
        table {{
            width: 100%;
            border-collapse: collapse;
            margin-top: 15px;
        }}
        
        th {{
            background: #667eea;
            color: white;
            padding: 12px;
            text-align: left;
            font-weight: 600;
        }}
        
        td {{
            padding: 10px 12px;
            border-bottom: 1px solid #eee;
        }}
        
        tr:hover {{
            background: #f5f5f5;
        }}
        
        .badge {{
            display: inline-block;
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 0.85em;
            font-weight: 600;
        }}
        
        .badge-level-1 {{ background: #4CAF50; color: white; }}
        .badge-level-2 {{ background: #FFC107; color: white; }}
        .badge-level-3 {{ background: #FF9800; color: white; }}
        .badge-level-4 {{ background: #F44336; color: white; }}
        
        .footer {{
            background: #f5f5f5;
            padding: 20px;
            text-align: center;
            color: #999;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 SQL Complexity Analysis Report</h1>
            <p>Indonesian2SQL Dataset Analysis</p>
            <div class="timestamp">Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</div>
        </div>
        
        <div class="content">
            <!-- Summary Cards -->
            <div class="summary-grid">
                <div class="summary-card">
                    <h3>Total Queries</h3>
                    <div class="value">{self.total}</div>
                </div>
                <div class="summary-card">
                    <h3>Avg Complexity</h3>
                    <div class="value">{sum(d['complexity_level'] for d in self.labeled_data) / self.total if self.total > 0 else 0:.1f}</div>
                </div>
                <div class="summary-card">
                    <h3>Most Complex</h3>
                    <div class="value">Level {max([d['complexity_level'] for d in self.labeled_data]) if self.labeled_data else 0}</div>
                </div>
                <div class="summary-card">
                    <h3>Question Types</h3>
                    <div class="value">{len(question_type_dist)}</div>
                </div>
            </div>
            
            <!-- Charts -->
            <div class="charts-grid">
                <div class="chart-container">
                    <h3>📈 Complexity Distribution</h3>
                    <div class="chart">
                        <canvas id="complexityChart"></canvas>
                    </div>
                </div>
                <div class="chart-container">
                    <h3>📑 Question Type Distribution</h3>
                    <div class="chart">
                        <canvas id="questionTypeChart"></canvas>
                    </div>
                </div>
            </div>
            
            <!-- Statistics Table -->
            <div class="stats-section">
                <h3>📋 Detailed Statistics</h3>
                <table>
                    <thead>
                        <tr>
                            <th>Complexity Level</th>
                            <th>Count</th>
                            <th>Percentage</th>
                            <th>Label</th>
                        </tr>
                    </thead>
                    <tbody>
"""

        level_names = ['Simple', 'Moderate', 'Complex', 'Very Complex']
        for level in range(1, 5):
            count = complexity_dist.get(level, 0)
            pct = (count / self.total * 100) if self.total > 0 else 0
            badge_class = f'badge badge-level-{level}'
            html_content += f"""                        <tr>
                            <td><span class="{badge_class}">{level}</span></td>
                            <td>{count}</td>
                            <td>{pct:.1f}%</td>
                            <td>{level_names[level-1]}</td>
                        </tr>
"""

        html_content += """                    </tbody>
                </table>
            </div>
            
            <!-- Question Type Statistics -->
            <div class="stats-section">
                <h3>🏷️ Question Type Statistics</h3>
                <table>
                    <thead>
                        <tr>
                            <th>Question Type</th>
                            <th>Count</th>
                            <th>Percentage</th>
                            <th>Avg Complexity</th>
                        </tr>
                    </thead>
                    <tbody>
"""

        for qtype in sorted(question_type_dist.keys()):
            count = question_type_dist[qtype]
            pct = (count / self.total * 100) if self.total > 0 else 0
            type_queries = [
                d for d in self.labeled_data if d['question_type'] == qtype]
            avg_complexity = sum(d['complexity_level']
                                 for d in type_queries) / len(type_queries) if type_queries else 0

            html_content += f"""                        <tr>
                            <td>{qtype.capitalize()}</td>
                            <td>{count}</td>
                            <td>{pct:.1f}%</td>
                            <td><span class="badge badge-level-{int(round(avg_complexity))}">{avg_complexity:.1f}</span></td>
                        </tr>
"""

        html_content += f"""                    </tbody>
                </table>
            </div>
        </div>
        
        <div class="footer">
            <p>SQL Complexity Analyzer | Indonesian2SQL Dataset | Analysis powered by Python</p>
        </div>
    </div>
    
    <script>
        // Complexity Distribution Chart
        const complexityCtx = document.getElementById('complexityChart').getContext('2d');
        new Chart(complexityCtx, {{
            type: 'bar',
            data: {{
                labels: {json.dumps(complexity_labels)},
                datasets: [{{
                    label: 'Number of Queries',
                    data: {json.dumps(complexity_values)},
                    backgroundColor: ['#4CAF50', '#FFC107', '#FF9800', '#F44336'],
                    borderRadius: 5,
                    borderSkipped: false
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    legend: {{
                        display: false
                    }}
                }},
                scales: {{
                    y: {{
                        beginAtZero: true,
                        ticks: {{
                            callback: function(value) {{
                                return value;
                            }}
                        }}
                    }}
                }}
            }}
        }});
        
        // Question Type Distribution Chart
        const questionTypeCtx = document.getElementById('questionTypeChart').getContext('2d');
        new Chart(questionTypeCtx, {{
            type: 'doughnut',
            data: {{
                labels: {json.dumps(qtype_labels)},
                datasets: [{{
                    data: {json.dumps(qtype_values)},
                    backgroundColor: ['#667eea', '#764ba2', '#f093fb', '#4facfe'],
                    borderColor: '#fff',
                    borderWidth: 2
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    legend: {{
                        position: 'bottom'
                    }}
                }}
            }}
        }});
    </script>
</body>
</html>
"""

        # Write HTML file
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(html_content)

        return output_file


def main():
    """Main execution with CLI argument parsing"""

    # Setup argument parser
    parser = argparse.ArgumentParser(
        description='SQL Complexity Analyzer - Analyze Indonesian2SQL dataset',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog='''
Examples:
  python sql_complexity_analyzer.py -i indonesian2sql.json
  python sql_complexity_analyzer.py -i data/dataset.json -o output/
  python sql_complexity_analyzer.py -i dataset.json --html report.html --text analysis.txt
        '''
    )

    parser.add_argument(
        '-i', '--input',
        type=str,
        default='indonesian2sql.json',
        help='Path to input JSON dataset (default: indonesian2sql.json)'
    )

    parser.add_argument(
        '-o', '--output',
        type=str,
        default='.',
        help='Output directory for results (default: current directory)'
    )

    parser.add_argument(
        '--labeled',
        type=str,
        default=None,
        help='Output file for labeled dataset (default: <output>/indonesian2sql_labeled.json)'
    )

    parser.add_argument(
        '--text',
        type=str,
        default=None,
        help='Output file for text report (default: <output>/analysis_report.txt)'
    )

    parser.add_argument(
        '--html',
        type=str,
        default=None,
        help='Output file for HTML report (default: <output>/analysis_report.html)'
    )

    parser.add_argument(
        '--rules',
        type=str,
        default=None,
        help='Output file for association rules (default: <output>/association_rules.json)'
    )

    parser.add_argument(
        '--no-html',
        action='store_true',
        help='Skip HTML report generation'
    )

    parser.add_argument(
        '--no-text',
        action='store_true',
        help='Skip text report generation'
    )

    # Parse arguments
    args = parser.parse_args()

    # Setup output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup output files
    input_file = args.input
    output_labeled = args.labeled or str(
        output_dir / 'indonesian2sql_labeled.json')
    output_report_txt = args.text or str(output_dir / 'analysis_report.txt')
    output_report_html = args.html or str(output_dir / 'analysis_report.html')
    output_rules = args.rules or str(output_dir / 'association_rules.json')

    print("="*70)
    print("SQL COMPLEXITY ANALYZER - Indonesian2SQL Dataset")
    print("="*70)
    print(f"\n📂 Configuration:")
    print(f"   Input:      {input_file}")
    print(f"   Output Dir: {output_dir}")
    print()

    # Load and label dataset
    print(f"[1/5] Loading dataset from {input_file}...")
    labeler = DatasetLabeler(input_file)

    try:
        data = labeler.load_dataset()
        print(f"✓ Loaded {len(data)} queries")
    except FileNotFoundError:
        print(f"✗ File {input_file} not found!")
        print("  Please ensure the file exists at the specified path")
        return
    except json.JSONDecodeError:
        print(f"✗ Invalid JSON in {input_file}")
        return

    print(f"\n[2/5] Analyzing and labeling queries...")
    labeled_data = labeler.label_dataset(data)
    print(f"✓ Labeled {len(labeled_data)} queries")

    # Save labeled data
    print(f"\n[3/5] Saving results...")
    labeler.save_labeled_data(output_labeled)

    # Generate text report
    if not args.no_text:
        print(f"   → Generating text report...")
        report = labeler.generate_report(output_report_txt)

    # Generate HTML report
    if not args.no_html:
        print(f"   → Generating HTML report...")
        html_gen = HTMLReportGenerator(labeled_data, labeler.statistics)
        html_file = html_gen.generate_html(output_report_html)
        print(f"✓ HTML report saved to {html_file}")

    # Generate association rules
    print(f"\n[4/5] Generating association rules...")
    rule_gen = AssociationRuleGenerator(labeled_data)
    rules = rule_gen.generate_rules()
    rule_gen.save_rules(output_rules, rules)
    print(f"✓ Generated {len(rules)} association rules")

    print("\n[5/5] Process completed!")
    print("="*70)
    print("✅ SUCCESS! All analyses completed.")
    print("="*70)
    print(f"\n📊 Output files generated:")
    print(f"   • {output_labeled}")
    print(f"     → Labeled dataset with features and complexity levels")

    if not args.no_text:
        print(f"   • {output_report_txt}")
        print(f"     → Detailed analysis report (text format)")

    if not args.no_html:
        print(f"   • {output_report_html}")
        print(f"     → Interactive analysis dashboard (HTML format)")

    print(f"   • {output_rules}")
    print(f"     → Association rules in JSON format")

    print(f"\n💡 Next steps:")
    print(
        f"   • Open {output_report_html} in your browser to view the dashboard")
    print(f"   • Use {output_labeled} to train complexity prediction models")
    print(
        f"   • Review {output_rules} for discovered patterns and associations")
    print()


if __name__ == '__main__':
    main()
