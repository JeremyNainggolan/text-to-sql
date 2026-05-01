#!/usr/bin/env python3
"""
Utility functions and examples for using the SQL Complexity Analyzer
"""

import json
from typing import Dict, List
from sql_complexity_analyzer import (
    SQLComplexityAnalyzer,
    DatasetLabeler,
    AssociationRuleGenerator
)


class LabelingValidator:
    """Validate and quality-check the labeled dataset"""

    def __init__(self, labeled_data: List[Dict]):
        self.data = labeled_data
        self.validation_results = {
            'total_items': len(labeled_data),
            'issues': [],
            'warnings': []
        }

    def validate_all(self):
        """Run all validation checks"""
        self.validate_completeness()
        self.validate_complexity_ranges()
        self.validate_feature_consistency()
        self.validate_question_types()
        return self.validation_results

    def validate_completeness(self):
        """Check if all required fields are present"""
        required_fields = [
            'query_id', 'question', 'sql', 'complexity_level',
            'question_type', 'attributes_involved', 'features'
        ]

        for idx, item in enumerate(self.data):
            for field in required_fields:
                if field not in item or item[field] is None:
                    self.validation_results['issues'].append(
                        f"Item {idx}: Missing field '{field}'"
                    )

    def validate_complexity_ranges(self):
        """Check if complexity levels are in valid range (1-4)"""
        for idx, item in enumerate(self.data):
            level = item.get('complexity_level')
            if level is None or level < 1 or level > 4:
                self.validation_results['issues'].append(
                    f"Item {idx}: Invalid complexity level {level}"
                )

    def validate_feature_consistency(self):
        """Check if features are logically consistent"""
        for idx, item in enumerate(self.data):
            features = item.get('features', {})

            # Subquery usually means higher complexity
            if features.get('has_subquery') and item['complexity_level'] < 2:
                self.validation_results['warnings'].append(
                    f"Item {idx}: Subquery present but complexity only Level 1"
                )

            # Multiple tables usually indicate joins
            if features.get('num_tables', 0) > 1 and features.get('num_joins') == 0:
                self.validation_results['warnings'].append(
                    f"Item {idx}: Multiple tables but no JOINs detected"
                )

    def validate_question_types(self):
        """Check if question types are valid"""
        valid_types = ['count', 'detail', 'filtering']
        for idx, item in enumerate(self.data):
            qtype = item.get('question_type')
            if qtype not in valid_types:
                self.validation_results['issues'].append(
                    f"Item {idx}: Invalid question type '{qtype}'"
                )

    def print_report(self):
        """Print validation report"""
        print("\n" + "="*70)
        print("LABELING VALIDATION REPORT")
        print("="*70)
        print(
            f"\nTotal items checked: {self.validation_results['total_items']}")

        if self.validation_results['issues']:
            print(
                f"\n❌ ISSUES FOUND: {len(self.validation_results['issues'])}")
            for issue in self.validation_results['issues'][:10]:
                print(f"   • {issue}")
            if len(self.validation_results['issues']) > 10:
                print(
                    f"   ... and {len(self.validation_results['issues']) - 10} more")
        else:
            print("\n✓ No critical issues found")

        if self.validation_results['warnings']:
            print(
                f"\n⚠️  WARNINGS: {len(self.validation_results['warnings'])}")
            for warning in self.validation_results['warnings'][:5]:
                print(f"   • {warning}")
            if len(self.validation_results['warnings']) > 5:
                print(
                    f"   ... and {len(self.validation_results['warnings']) - 5} more")


class ExportFormatter:
    """Format labeled data for different use cases"""

    @staticmethod
    def export_for_ml_training(labeled_data: List[Dict], output_file: str):
        """Export in format suitable for ML model training"""
        training_data = []

        for item in labeled_data:
            features = item['features']

            # Flatten features for ML input
            ml_item = {
                'query_id': item['query_id'],
                'label': item['complexity_level'],
                'question_type': item['question_type'],
                'num_tables': features['num_tables'],
                'num_joins': features['num_joins'],
                'has_group_by': int(features['has_group_by']),
                'has_having': int(features['has_having']),
                'has_order_by': int(features['has_order_by']),
                'has_subquery': int(features['has_subquery']),
                'num_where_conditions': features['num_where_conditions'],
                'num_logical_operators': features['num_logical_operators'],
                'has_aggregation': int(features['has_aggregation']),
                'has_window_function': int(features['has_window_function']),
                'has_set_operation': int(features['has_set_operation']),
                'num_nested_levels': features['num_nested_levels'],
            }
            training_data.append(ml_item)

        with open(output_file, 'w') as f:
            json.dump(training_data, f, indent=2)
        print(f"✓ ML training data exported to {output_file}")

    @staticmethod
    def export_summary_stats(labeled_data: List[Dict], output_file: str):
        """Export summary statistics"""
        stats = {
            'total_queries': len(labeled_data),
            'complexity_distribution': {},
            'question_type_distribution': {},
            'average_features_by_complexity': {}
        }

        # Distribution
        complexity_counts = {}
        question_type_counts = {}

        for item in labeled_data:
            level = item['complexity_level']
            qtype = item['question_type']

            complexity_counts[level] = complexity_counts.get(level, 0) + 1
            question_type_counts[qtype] = question_type_counts.get(
                qtype, 0) + 1

        stats['complexity_distribution'] = complexity_counts
        stats['question_type_distribution'] = question_type_counts

        # Average features by complexity
        for level in range(1, 5):
            level_items = [
                d for d in labeled_data if d['complexity_level'] == level]
            if level_items:
                avg_features = {
                    'num_tables': sum(d['features']['num_tables'] for d in level_items) / len(level_items),
                    'num_joins': sum(d['features']['num_joins'] for d in level_items) / len(level_items),
                    'num_where_conditions': sum(d['features']['num_where_conditions'] for d in level_items) / len(level_items),
                }
                stats['average_features_by_complexity'][f'Level {level}'] = avg_features

        with open(output_file, 'w') as f:
            json.dump(stats, f, indent=2)
        print(f"✓ Summary statistics exported to {output_file}")


class ExampleQueries:
    """Generate example queries for each complexity level"""

    @staticmethod
    def get_examples() -> Dict:
        """Return example queries for each complexity level"""
        return {
            'Level 1': {
                'description': 'Simple - Single table, basic SELECT',
                'examples': [
                    {
                        'question': 'Berapa jumlah mahasiswa?',
                        'sql': 'SELECT COUNT(*) FROM mahasiswa',
                        'features': {
                            'num_tables': 1,
                            'num_joins': 0,
                            'has_group_by': False,
                            'has_subquery': False
                        }
                    },
                    {
                        'question': 'Siapa saja mahasiswa dengan status aktif?',
                        'sql': 'SELECT * FROM mahasiswa WHERE status = "aktif"',
                        'features': {
                            'num_tables': 1,
                            'num_joins': 0,
                            'has_group_by': False,
                            'has_subquery': False
                        }
                    }
                ]
            },
            'Level 2': {
                'description': 'Moderate - JOIN and/or aggregation',
                'examples': [
                    {
                        'question': 'Berapa jumlah mahasiswa per prodi?',
                        'sql': 'SELECT prodi, COUNT(*) FROM mahasiswa GROUP BY prodi',
                        'features': {
                            'num_tables': 1,
                            'num_joins': 0,
                            'has_group_by': True,
                            'has_aggregation': True
                        }
                    },
                    {
                        'question': 'Apa nama dan prodi dari setiap mahasiswa?',
                        'sql': 'SELECT m.nama, p.nama_prodi FROM mahasiswa m JOIN prodi p ON m.prodi_id = p.id',
                        'features': {
                            'num_tables': 2,
                            'num_joins': 1,
                            'has_group_by': False,
                            'has_aggregation': False
                        }
                    }
                ]
            },
            'Level 3': {
                'description': 'Complex - Multiple JOINs and GROUP BY',
                'examples': [
                    {
                        'question': 'Berapa jumlah mahasiswa aktif per prodi per jenjang?',
                        'sql': '''SELECT p.nama_prodi, j.nama_jenjang, COUNT(*) 
                                 FROM mahasiswa m 
                                 JOIN prodi p ON m.prodi_id = p.id 
                                 JOIN jenjang j ON m.jenjang_id = j.id 
                                 WHERE m.status = "aktif" 
                                 GROUP BY p.id, j.id''',
                        'features': {
                            'num_tables': 3,
                            'num_joins': 2,
                            'has_group_by': True,
                            'has_aggregation': True,
                            'has_subquery': False
                        }
                    }
                ]
            },
            'Level 4': {
                'description': 'Very Complex - Subqueries or window functions',
                'examples': [
                    {
                        'question': 'Berapa persentase mahasiswa per prodi?',
                        'sql': '''SELECT prodi, COUNT(*) as count,
                                 ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM mahasiswa), 2) as percentage
                                 FROM mahasiswa 
                                 GROUP BY prodi''',
                        'features': {
                            'num_tables': 1,
                            'num_joins': 0,
                            'has_group_by': True,
                            'has_subquery': True,
                            'num_nested_levels': 2
                        }
                    }
                ]
            }
        }

    @staticmethod
    def print_examples():
        """Print all examples"""
        examples = ExampleQueries.get_examples()
        for level, data in examples.items():
            print(f"\n{level}: {data['description']}")
            print("-" * 70)
            for i, example in enumerate(data['examples'], 1):
                print(f"\n  Example {i}:")
                print(f"  Question: {example['question']}")
                print(f"  SQL: {example['sql'][:70]}...")
                print(f"  Key Features: ", end="")
                features = [k for k, v in example['features'].items() if v]
                print(", ".join(features) if features else "Simple query")


def interactive_mode():
    """Interactive mode for testing queries"""
    analyzer = SQLComplexityAnalyzer()

    print("\n" + "="*70)
    print("INTERACTIVE COMPLEXITY ANALYZER")
    print("="*70)
    print("Enter SQL queries to analyze their complexity.")
    print("Type 'exit' to quit, 'examples' to see example queries.")
    print()

    while True:
        sql = input("Enter SQL query: ").strip()

        if sql.lower() == 'exit':
            break
        elif sql.lower() == 'examples':
            ExampleQueries.print_examples()
            continue
        elif not sql:
            continue

        try:
            features = analyzer.analyze_query(sql)
            complexity = analyzer.classify_complexity(features)

            print(f"\nComplexity Level: {complexity}")
            print("Features:")
            for feature, value in features.items():
                print(f"  • {feature}: {value}")
            print()

        except Exception as e:
            print(f"Error analyzing query: {str(e)}\n")


if __name__ == '__main__':
    print("Utility Module for SQL Complexity Analyzer")
    print("\nAvailable classes:")
    print("  • LabelingValidator - Validate labeled dataset quality")
    print("  • ExportFormatter - Export data in different formats")
    print("  • ExampleQueries - Example queries for each complexity level")
    print("\nRun main analyzer with: python sql_complexity_analyzer.py")
    print("For interactive mode: python -c 'from analyzer_utils import interactive_mode; interactive_mode()'")
