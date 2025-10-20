#!/usr/bin/env python3
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
import json
import os

def load_data():
    """Load the extracted metrics and accuracy results."""
    print("Loading data...")
    
    global benchmark, processed_type
    
    processed_type = "shuffled-sentence"
    benchmark = "math"

    # Load extracted metrics
    df_metrics = pd.read_csv(f'outputs/{processed_type}/metrics/{benchmark}/extracted_metrics-{processed_type}-metrics-all.csv')
    
    # Load accuracy results
    df_accuracy = pd.read_csv(f'accuracy_results_{benchmark}.csv')
    
    # Merge the data
    df = df_metrics.merge(df_accuracy, 
                         left_on=['question', 'output_num'], 
                         right_on=['Question', 'Output_Index'], 
                         how='inner')
    
    print(f"Loaded {len(df)} records")
    print(f"Questions: {df['question'].nunique()}")
    print(f"Outputs per question: {len(df) // df['question'].nunique()}")
    print(f"Overall accuracy rate: {df['Accuracy'].mean():.3f}")
    
    return df

def get_metric_configurations():
    """Define which metrics to evaluate and their optimization directions."""
    return {
        # Input metrics (higher is better for probabilities, lower is better for others)
        'input_log_likelihood': 'higher',
        'input_avg_log_likelihood': 'higher', 
        'input_cross_entropy': 'lower',
        'input_avg_cross_entropy': 'lower',
        'input_entropy': 'lower',
        'input_avg_probability': 'higher',
        'input_avg_surprisal': 'lower',
        'input_perplexity': 'lower',
        
        # Output metrics
        'output_log_likelihood': 'higher',
        'output_avg_log_likelihood': 'higher',
        'output_cross_entropy': 'lower',
        'output_avg_cross_entropy': 'lower',
        'output_entropy': 'lower',
        'output_avg_probability': 'higher',
        'output_avg_surprisal': 'lower',
        'output_perplexity': 'lower',
        
        # Conditional probabilities (higher is better)
        'p_x_given_y': 'higher',
        'p_y_given_x': 'higher',
        'avg_p_x_given_y': 'higher',
        'avg_p_y_given_x': 'higher',
        
        # Log probability differences (interpretation depends on context)
        'log_p_x': 'higher',
        'log_p_y': 'higher',
        'log_p_x_given_y': 'higher',
        'log_p_y_given_x': 'higher',
        'log_p_x_minus_log_p_x_given_y': 'higher',  # Could be positive or negative
        'log_p_y_minus_log_p_y_given_x': 'higher',  # Could be positive or negative
    }

def select_best_outputs_by_metric(df: pd.DataFrame, metric: str, direction: str) -> pd.DataFrame:
    """
    Select the best output from each question based on a metric.
    
    Args:
        df: DataFrame with metrics and accuracy
        metric: Column name of the metric to evaluate
        direction: 'higher' or 'lower' to determine what's better
    
    Returns:
        DataFrame with one row per question (the best output for each)
    """
    if direction == 'higher':
        best_outputs = df.loc[df.groupby('question')[metric].idxmax()]
    else:  # lower is better
        best_outputs = df.loc[df.groupby('question')[metric].idxmin()]
    
    return best_outputs

def evaluate_all_metrics(df: pd.DataFrame) -> Dict:
    """
    Evaluate all metrics by selecting best outputs and calculating accuracy.
    
    Returns:
        Dictionary with results for each metric
    """
    metric_configs = get_metric_configurations()
    results = {}
    
    print("\n" + "="*80)
    print("METRIC EVALUATION RESULTS")
    print("="*80)
    
    for metric, direction in metric_configs.items():
        if metric not in df.columns:
            print(f"Warning: {metric} not found in data, skipping...")
            continue
            
        print(f"\nEvaluating: {metric} ({direction} is better)")
        
        # Select best outputs for each question
        selected_outputs = select_best_outputs_by_metric(df, metric, direction)
        
        # Calculate accuracy of the selected set
        selected_accuracy = selected_outputs['Accuracy'].mean()
        selected_correct = selected_outputs['Accuracy'].sum()
        total_selected = len(selected_outputs)
        
        # Store results
        results[metric] = {
            'direction': direction,
            'selected_accuracy': selected_accuracy,
            'selected_correct': selected_correct,
            'total_selected': total_selected,
            'selected_outputs': selected_outputs,
            'improvement_over_random': selected_accuracy - df['Accuracy'].mean()
        }
        
        print(f"  Selected accuracy: {selected_accuracy:.3f} ({selected_correct}/{total_selected})")
        print(f"  Improvement over random: {selected_accuracy - df['Accuracy'].mean():.3f}")
        
        # Check if this selection method is better than random
        if selected_accuracy > df['Accuracy'].mean():
            print(f"  ✓ Better than random selection")
        elif selected_accuracy < df['Accuracy'].mean():
            print(f"  ✗ Worse than random selection")
        else:
            print(f"  - Same as random selection")
    
    return results

def generate_summary_report(results: Dict, overall_accuracy: float) -> pd.DataFrame:
    """Generate a summary report of all metrics."""
    summary_data = []
    
    for metric, result in results.items():
        summary_data.append({
            'Metric': metric,
            'Direction': result['direction'],
            'Selected_Accuracy': result['selected_accuracy'],
            'Selected_Correct': result['selected_correct'],
            'Total_Selected': result['total_selected'],
            'Improvement_Over_Random': result['improvement_over_random'],
            'Better_Than_Random': result['selected_accuracy'] > overall_accuracy,
            'Worse_Than_Random': result['selected_accuracy'] < overall_accuracy,
            'Same_As_Random': result['selected_accuracy'] == overall_accuracy
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Sort by improvement over random (best first)
    summary_df = summary_df.sort_values('Improvement_Over_Random', ascending=False)
    
    return summary_df

def save_results(results: Dict, summary_df: pd.DataFrame):
    """Save results to files."""
    
    # Save summary report
    input_file = f'outputs/{processed_type}/metrics/{benchmark}/{processed_type}-metrics-all.json'
    filename = os.path.splitext(os.path.basename(input_file))[0]
    summary_df.to_csv(f'outputs/{processed_type}/metrics/{benchmark}/metric_selection_summary-{filename}.csv', index=False)
    print(f"\nSummary saved to: outputs/{processed_type}/metrics/{benchmark}/metric_selection_summary-{filename}.csv")
    
    # Save detailed results for each metric
    detailed_results = {}
    
    for metric, result in results.items():
        detailed_results[metric] = {
            'direction': result['direction'],
            'selected_accuracy': float(result['selected_accuracy']),
            'selected_correct': int(result['selected_correct']),
            'total_selected': int(result['total_selected']),
            'improvement_over_random': float(result['improvement_over_random']),
            #'selected_outputs': result['selected_outputs'].to_dict('records')
        }
    
    with open(f'outputs/{processed_type}/metrics/{benchmark}/metric_selection_detailed-{filename}.json', 'w') as f:
        json.dump(detailed_results, f, indent=2)
    
    print(f"Detailed results saved to: outputs/{processed_type}/metrics/{benchmark}/metric_selection_detailed-{filename}.json")

def print_top_performers(summary_df: pd.DataFrame, overall_accuracy: float):
    """Print the top performing metrics."""
    print("\n" + "="*80)
    print("TOP PERFORMING METRICS")
    print("="*80)
    
    # Top 10 best performing metrics
    print(f"\nTop 10 Best Performing Metrics (vs random: {overall_accuracy:.3f}):")
    top_performers = summary_df[summary_df['Better_Than_Random']].head(10)
    for _, row in top_performers.iterrows():
        print(f"  {row['Metric']}: {row['Selected_Accuracy']:.3f} "
              f"(improvement: {row['Improvement_Over_Random']:.3f})")
    
    # Top 10 worst performing metrics
    print(f"\nTop 10 Worst Performing Metrics:")
    worst_performers = summary_df[summary_df['Worse_Than_Random']].head(10)
    for _, row in worst_performers.iterrows():
        print(f"  {row['Metric']}: {row['Selected_Accuracy']:.3f} "
              f"(degradation: {row['Improvement_Over_Random']:.3f})")
    
    # Metrics with no improvement
    no_improvement = summary_df[summary_df['Same_As_Random']]
    if len(no_improvement) > 0:
        print(f"\nMetrics with No Improvement ({len(no_improvement)}):")
        for _, row in no_improvement.iterrows():
            print(f"  {row['Metric']}")

def analyze_by_category(summary_df: pd.DataFrame):
    """Analyze performance by metric categories."""
    print("\n" + "="*80)
    print("METRIC CATEGORY ANALYSIS")
    print("="*80)
    
    # Categorize metrics
    def categorize_metric(metric):
        if metric.startswith('input_'):
            return 'Input Metrics'
        elif metric.startswith('output_'):
            return 'Output Metrics'
        elif 'p_' in metric and not metric.startswith('log_p'):
            return 'Conditional Probabilities'
        elif metric.startswith('log_p'):
            return 'Log Probability Differences'
        else:
            return 'Other'
    
    summary_df['Category'] = summary_df['Metric'].apply(categorize_metric)
    
    # Calculate category statistics
    category_stats = summary_df.groupby('Category').agg({
        'Selected_Accuracy': ['mean', 'count'],
        'Improvement_Over_Random': ['mean', 'count'],
        'Better_Than_Random': 'sum',
        'Worse_Than_Random': 'sum',
        'Same_As_Random': 'sum'
    }).round(3)
    
    # Flatten column names
    category_stats.columns = ['_'.join(col).strip() for col in category_stats.columns]
    
    for category in category_stats.index:
        stats = category_stats.loc[category]
        print(f"\n{category} ({stats['Selected_Accuracy_count']} metrics):")
        print(f"  Average accuracy: {stats['Selected_Accuracy_mean']:.3f}")
        print(f"  Average improvement: {stats['Improvement_Over_Random_mean']:.3f}")
        print(f"  Better than random: {stats['Better_Than_Random_sum']}")
        print(f"  Worse than random: {stats['Worse_Than_Random_sum']}")
        print(f"  Same as random: {stats['Same_As_Random_sum']}")

def main():
    """Main function to run the metric evaluation."""
    print("=== Self-Certainty Metric Selection Evaluation ===")
    
    # Load data
    df = load_data()
    overall_accuracy = df['Accuracy'].mean()
    
    # Evaluate all metrics
    results = evaluate_all_metrics(df)
    
    # Generate summary report
    summary_df = generate_summary_report(results, overall_accuracy)
    
    # Print top performers
    print_top_performers(summary_df, overall_accuracy)
    
    # Analyze by categories
    analyze_by_category(summary_df)
    
    # Save results
    save_results(results, summary_df)
    
    # Print overall statistics
    print("\n" + "="*80)
    print("OVERALL STATISTICS")
    print("="*80)
    
    total_metrics = len(summary_df)
    better_than_random = summary_df['Better_Than_Random'].sum()
    worse_than_random = summary_df['Worse_Than_Random'].sum()
    same_as_random = summary_df['Same_As_Random'].sum()
    
    print(f"Total metrics evaluated: {total_metrics}")
    print(f"Better than random: {better_than_random} ({better_than_random/total_metrics*100:.1f}%)")
    print(f"Worse than random: {worse_than_random} ({worse_than_random/total_metrics*100:.1f}%)")
    print(f"Same as random: {same_as_random} ({same_as_random/total_metrics*100:.1f}%)")
    
    if better_than_random > 0:
        best_metric = summary_df.iloc[0]
        print(f"\nBest performing metric: {best_metric['Metric']}")
        print(f"  Accuracy: {best_metric['Selected_Accuracy']:.3f}")
        print(f"  Improvement over random: {best_metric['Improvement_Over_Random']:.3f}")
    
    print(f"\nResults saved to:")
    print(f"  - metric_selection_summary.csv")
    print(f"  - metric_selection_detailed.json")

if __name__ == "__main__":
    main()
