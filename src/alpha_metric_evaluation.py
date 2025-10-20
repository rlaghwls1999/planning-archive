#!/usr/bin/env python3
"""
Script to evaluate alpha metrics and find the best alpha value for each metric.
Loads 1to-1at0-1.json and accuracy results, then calculates which alpha value
gives the highest accuracy for each metric.
"""

import json
import csv
import argparse
from pathlib import Path
from collections import defaultdict
import statistics


def load_alpha_data(filepath: str):
    """Load the alpha metrics data from JSON file."""
    with open(filepath, 'r') as f:
        return json.load(f)


def load_accuracy_data(filepath: str):
    """Load accuracy results from CSV file."""
    accuracy_lookup = {}
    with open(filepath, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (int(row['Question']), int(row['Output_Index']))
            accuracy_lookup[key] = row['Accuracy'] == 'True'
    return accuracy_lookup


def extract_alpha_metrics(data):
    """Extract all unique alpha metrics from the data."""
    metrics = set()
    
    for question in data:
        if 'alpha_metrics' in question:
            for output_metrics in question['alpha_metrics']:
                if 'alpha_values' in output_metrics:
                    for alpha_key, alpha_metrics in output_metrics['alpha_values'].items():
                        for metric_name in alpha_metrics.keys():
                            metrics.add(metric_name)
    
    return sorted(list(metrics))


def get_alpha_values(data):
    """Extract all alpha values from the data."""
    alpha_values = set()
    
    for question in data:
        if 'alpha_metrics' in question:
            for output_metrics in question['alpha_metrics']:
                if 'alpha_values' in output_metrics:
                    for alpha_key in output_metrics['alpha_values'].keys():
                        # Extract alpha value from key like "alpha_-1.0"
                        alpha_val = float(alpha_key.split('_')[1])
                        alpha_values.add(alpha_val)
    
    return sorted(list(alpha_values))


def calculate_metric_accuracy(data, accuracy_lookup, metric_name, alpha_value):
    """Calculate accuracy for a specific metric and alpha value."""
    correct_predictions = 0
    total_predictions = 0
    
    for question in data:
        question_num = question['question']
        
        if 'alpha_metrics' not in question:
            continue
            
        # Find the best output for this question based on the metric
        best_output_idx = None
        best_value = None
        is_higher_better = True  # Assume higher is better, will adjust per metric
        
        for output_metrics in question['alpha_metrics']:
            output_idx = output_metrics['output_index']
            alpha_key = f"alpha_{alpha_value}"
            
            if alpha_key in output_metrics['alpha_values']:
                if metric_name in output_metrics['alpha_values'][alpha_key]:
                    value = output_metrics['alpha_values'][alpha_key][metric_name]
                    
                    if best_value is None:
                        best_value = value
                        best_output_idx = output_idx
                    else:
                        # For most metrics, higher is better, but some might be lower
                        if value > best_value:
                            best_value = value
                            best_output_idx = output_idx
        
        if best_output_idx is not None:
            total_predictions += 1
            key = (question_num, best_output_idx)
            if key in accuracy_lookup and accuracy_lookup[key]:
                correct_predictions += 1
    
    return correct_predictions / total_predictions if total_predictions > 0 else 0.0


def evaluate_all_metrics(data, accuracy_lookup):
    """Evaluate all metrics across all alpha values."""
    metrics = extract_alpha_metrics(data)
    alpha_values = get_alpha_values(data)
    
    print(f"Found {len(metrics)} metrics: {metrics}")
    print(f"Found {len(alpha_values)} alpha values: {alpha_values}")
    
    results = {}
    
    for metric_name in metrics:
        print(f"\nEvaluating metric: {metric_name}")
        metric_results = {}
        
        for alpha_value in alpha_values:
            accuracy = calculate_metric_accuracy(data, accuracy_lookup, metric_name, alpha_value)
            metric_results[alpha_value] = accuracy
            print(f"  Alpha {alpha_value}: {accuracy:.4f}")
        
        # Find best alpha for this metric
        best_alpha = max(metric_results.keys(), key=lambda k: metric_results[k])
        best_accuracy = metric_results[best_alpha]
        
        results[metric_name] = {
            'best_alpha': best_alpha,
            'best_accuracy': best_accuracy,
            'all_results': metric_results
        }
        
        print(f"  Best alpha: {best_alpha} with accuracy: {best_accuracy:.4f}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate alpha metrics and find best alpha values")
    parser.add_argument("--alpha_data", default="1to-1at0-1.json", 
                       help="Path to alpha metrics JSON file")
    parser.add_argument("--accuracy_data", default="accuracy_results_math.csv",
                       help="Path to accuracy results CSV file")
    parser.add_argument("--output", help="Output file for results (optional)")
    
    args = parser.parse_args()
    
    # Load data
    print(f"Loading alpha data from {args.alpha_data}...")
    alpha_data = load_alpha_data(args.alpha_data)
    
    print(f"Loading accuracy data from {args.accuracy_data}...")
    accuracy_lookup = load_accuracy_data(args.accuracy_data)
    
    print(f"Loaded {len(alpha_data)} questions")
    print(f"Loaded {len(accuracy_lookup)} accuracy entries")
    
    # Evaluate metrics
    results = evaluate_all_metrics(alpha_data, accuracy_lookup)
    
    # Print summary
    print("\n" + "="*80)
    print("SUMMARY: Best alpha values for each metric")
    print("="*80)
    
    for metric_name, result in results.items():
        print(f"{metric_name:50} | Alpha: {result['best_alpha']:6.1f} | Accuracy: {result['best_accuracy']:.4f}")
    
    # Save results if output file specified
    if args.output:
        print(f"\nSaving results to {args.output}...")
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print("Results saved successfully!")


if __name__ == "__main__":
    main()

