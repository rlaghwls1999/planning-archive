#!/usr/bin/env python3
"""
Script to create alpha-weighted metrics from 8B-all.json.
Calculates various alpha-weighted combinations of metrics for each question and output.
"""

import json
import argparse
import sys
from typing import Dict, Any, List
import statistics
from collections import defaultdict


def load_json_file(filepath: str) -> List[Dict[str, Any]]:
    """Load JSON data from file."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: File {filepath} not found.")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON in {filepath}: {e}")
        sys.exit(1)


def collect_metric_values(data: List[Dict[str, Any]]) -> Dict[str, List[float]]:
    """Collect all metric values from the dataset."""
    metrics = defaultdict(list)
    
    for question in data:
        # Input metrics
        if "input" in question and "metrics" in question["input"]:
            input_metrics = question["input"]["metrics"]
            for key, value in input_metrics.items():
                if isinstance(value, (int, float)):
                    metrics[f"input_{key}"].append(value)
        
        # Output metrics
        if "outputs" in question:
            for output in question["outputs"]:
                for key, value in output.items():
                    if isinstance(value, (int, float)):
                        metrics[f"output_{key}"].append(value)
        
        # Conditional metrics
        if "conditional_metrics" in question:
            for cond_metric in question["conditional_metrics"]:
                for key, value in cond_metric.items():
                    if isinstance(value, (int, float)):
                        metrics[f"conditional_{key}"].append(value)
        
        # Fullstring metrics
        if "fullstring_metrics" in question:
            for fullstring_metric in question["fullstring_metrics"]:
                for key, value in fullstring_metric.items():
                    if isinstance(value, (int, float)):
                        metrics[f"fullstring_{key}"].append(value)
        
        # Masked logprob metrics
        if "masked_logprob_sum" in question:
            for masked_metric in question["masked_logprob_sum"]:
                for key, value in masked_metric.items():
                    if isinstance(value, (int, float)):
                        metrics[f"masked_{key}"].append(value)
    
    return dict(metrics)


def calculate_normalization_stats(metrics: Dict[str, List[float]]) -> Dict[str, Dict[str, float]]:
    """Calculate mean and standard deviation for normalization."""
    stats = {}
    
    for metric_name, values in metrics.items():
        if values and len(values) > 1:
            stats[metric_name] = {
                "mean": statistics.mean(values),
                "std": statistics.stdev(values)
            }
        elif values:
            # Single value case
            stats[metric_name] = {
                "mean": values[0],
                "std": 1.0  # Avoid division by zero
            }
    
    return stats


def normalize_value(value: float, mean: float, std: float) -> float:
    """Normalize a value using z-score normalization."""
    if std == 0:
        return 0.0
    return (value - mean) / std


def calculate_alpha_metrics(question_data: Dict[str, Any], alpha_range: List[float], normalization_stats: Dict[str, Dict[str, float]]) -> Dict[str, Any]:
    """Calculate alpha-weighted metrics for a single question."""
    result = {
        "question": question_data["question"],
        "input": question_data["input"].copy(),
        "alpha_metrics": []
    }
    
    # Get input metrics
    input_metrics = question_data["input"]["metrics"]
    
    # Process each output
    if "outputs" in question_data:
        for output_idx, output in enumerate(question_data["outputs"]):
            output_alpha_metrics = {
                "output_index": output_idx,
                "alpha_values": {}
            }
            
            # Get conditional metrics for this output
            conditional_metrics = None
            if "conditional_metrics" in question_data and output_idx < len(question_data["conditional_metrics"]):
                conditional_metrics = question_data["conditional_metrics"][output_idx]
            
            # Get fullstring metrics for this output
            fullstring_metrics = None
            if "fullstring_metrics" in question_data and output_idx < len(question_data["fullstring_metrics"]):
                fullstring_metrics = question_data["fullstring_metrics"][output_idx]
            
            # Get masked logprob sum for this output
            masked_logprob = None
            if "masked_logprob_sum" in question_data and output_idx < len(question_data["masked_logprob_sum"]):
                masked_logprob = question_data["masked_logprob_sum"][output_idx]
            
            # Calculate metrics for each alpha value
            for alpha in alpha_range:
                alpha_key = f"alpha_{alpha}"
                alpha_metrics = {}
                
                # 1. log p(x|y) - α * p(x) (normalized)
                if conditional_metrics and "log_p_input_given_output" in conditional_metrics:
                    cond_key = "conditional_log_p_input_given_output"
                    input_key = "input_log_likelihood"
                    if cond_key in normalization_stats and input_key in normalization_stats:
                        norm_cond = normalize_value(
                            conditional_metrics["log_p_input_given_output"],
                            normalization_stats[cond_key]["mean"],
                            normalization_stats[cond_key]["std"]
                        )
                        norm_input = normalize_value(
                            input_metrics["log_likelihood"],
                            normalization_stats[input_key]["mean"],
                            normalization_stats[input_key]["std"]
                        )
                        print(f"norm_cond, norm_input: {norm_cond}, {norm_input}")
                        alpha_metrics["log_p_input_given_output_minus_alpha_p_x"] = norm_cond - alpha * norm_input
                
                # 2. log p(y|x) - α * p(y) (normalized)
                if conditional_metrics and "log_p_output_given_input" in conditional_metrics:
                    cond_key = "conditional_log_p_output_given_input"
                    output_key = "output_log_likelihood"
                    if cond_key in normalization_stats and output_key in normalization_stats:
                        norm_cond = normalize_value(
                            conditional_metrics["log_p_output_given_input"],
                            normalization_stats[cond_key]["mean"],
                            normalization_stats[cond_key]["std"]
                        )
                        norm_output = normalize_value(
                            output["log_likelihood"],
                            normalization_stats[output_key]["mean"],
                            normalization_stats[output_key]["std"]
                        )
                        alpha_metrics["log_p_output_given_input_minus_alpha_p_y"] = norm_cond - alpha * norm_output
                
                # 3. H(X,Y) - α * H(X) (normalized)
                if fullstring_metrics and "sequence_entropy" in fullstring_metrics:
                    fullstring_key = "fullstring_sequence_entropy"
                    input_key = "input_sequence_entropy"
                    if fullstring_key in normalization_stats and input_key in normalization_stats:
                        norm_fullstring = normalize_value(
                            fullstring_metrics["sequence_entropy"],
                            normalization_stats[fullstring_key]["mean"],
                            normalization_stats[fullstring_key]["std"]
                        )
                        norm_input = normalize_value(
                            input_metrics["sequence_entropy"],
                            normalization_stats[input_key]["mean"],
                            normalization_stats[input_key]["std"]
                        )
                        alpha_metrics["sequence_entropy_minus_alpha_h_x"] = norm_fullstring - alpha * norm_input
                
                # 4. H(X,Y) - α * H(Y) (normalized)
                if fullstring_metrics and "sequence_entropy" in fullstring_metrics:
                    fullstring_key = "fullstring_sequence_entropy"
                    output_key = "output_sequence_entropy"
                    if fullstring_key in normalization_stats and output_key in normalization_stats:
                        norm_fullstring = normalize_value(
                            fullstring_metrics["sequence_entropy"],
                            normalization_stats[fullstring_key]["mean"],
                            normalization_stats[fullstring_key]["std"]
                        )
                        norm_output = normalize_value(
                            output["sequence_entropy"],
                            normalization_stats[output_key]["mean"],
                            normalization_stats[output_key]["std"]
                        )
                        alpha_metrics["sequence_entropy_minus_alpha_h_y"] = norm_fullstring - alpha * norm_output
                
                # 5. confidence(X,Y) - α * confidence(X) (normalized)
                if fullstring_metrics and "full_string_confidence" in fullstring_metrics:
                    fullstring_key = "fullstring_full_string_confidence"
                    input_key = "input_full_string_confidence"
                    if fullstring_key in normalization_stats and input_key in normalization_stats:
                        norm_fullstring = normalize_value(
                            fullstring_metrics["full_string_confidence"],
                            normalization_stats[fullstring_key]["mean"],
                            normalization_stats[fullstring_key]["std"]
                        )
                        norm_input = normalize_value(
                            input_metrics["full_string_confidence"],
                            normalization_stats[input_key]["mean"],
                            normalization_stats[input_key]["std"]
                        )
                        alpha_metrics["full_string_confidence_minus_alpha_confidence_x"] = norm_fullstring - alpha * norm_input
                
                # 6. confidence(X,Y) - α * confidence(Y) (normalized)
                if fullstring_metrics and "full_string_confidence" in fullstring_metrics:
                    fullstring_key = "fullstring_full_string_confidence"
                    output_key = "output_full_string_confidence"
                    if fullstring_key in normalization_stats and output_key in normalization_stats:
                        norm_fullstring = normalize_value(
                            fullstring_metrics["full_string_confidence"],
                            normalization_stats[fullstring_key]["mean"],
                            normalization_stats[fullstring_key]["std"]
                        )
                        norm_output = normalize_value(
                            output["full_string_confidence"],
                            normalization_stats[output_key]["mean"],
                            normalization_stats[output_key]["std"]
                        )
                        alpha_metrics["full_string_confidence_minus_alpha_confidence_y"] = norm_fullstring - alpha * norm_output
                
                # 7. log likelihood(y) - masked log likelihood(y) / 100 (normalized)
                if masked_logprob and "masked_logprob_sum" in masked_logprob:
                    output_key = "output_avg_log_likelihood"
                    masked_key = "masked_masked_logprob_sum"
                    if output_key in normalization_stats and masked_key in normalization_stats:
                        norm_output = normalize_value(
                            output["avg_log_likelihood"],
                            normalization_stats[output_key]["mean"],
                            normalization_stats[output_key]["std"]
                        )
                        norm_masked = normalize_value(
                            masked_logprob["masked_logprob_sum"] / 100,
                            normalization_stats[masked_key]["mean"] / 100,
                            normalization_stats[masked_key]["std"] / 100
                        )
                        alpha_metrics["avg_log_likelihood_minus_masked_logprob_over_100"] = norm_output - norm_masked
                
                output_alpha_metrics["alpha_values"][alpha_key] = alpha_metrics
            
            result["alpha_metrics"].append(output_alpha_metrics)
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Create alpha-weighted metrics from 8B-all.json"
    )
    parser.add_argument(
        "--input", 
        required=True,
        help="Path to the input JSON file (e.g., 8B-all.json)"
    )
    parser.add_argument(
        "--output", 
        help="Output file path (default: alpha_metrics.json)"
    )
    parser.add_argument(
        "--alpha_min", 
        type=float, 
        default=0.0,
        help="Minimum alpha value (default: 0.0)"
    )
    parser.add_argument(
        "--alpha_max", 
        type=float, 
        default=1.0,
        help="Maximum alpha value (default: 1.0)"
    )
    parser.add_argument(
        "--alpha_step", 
        type=float, 
        default=0.1,
        help="Alpha step size (default: 0.1)"
    )
    
    args = parser.parse_args()
    
    # Generate alpha range
    alpha_range = []
    current_alpha = args.alpha_min
    while current_alpha <= args.alpha_max + 1e-9:  # Add small epsilon to handle floating point precision
        alpha_range.append(round(current_alpha, 3))
        current_alpha += args.alpha_step
    
    print(f"Alpha range: {alpha_range}")
    
    # Load the JSON file
    print(f"Loading {args.input}...")
    data = load_json_file(args.input)
    
    # Calculate normalization statistics
    print("Calculating normalization statistics...")
    all_metrics = collect_metric_values(data)
    normalization_stats = calculate_normalization_stats(all_metrics)
    
    print(f"Calculated stats for {len(normalization_stats)} metrics")
    
    # Process each question
    print("Processing questions...")
    results = []
    
    for i, question in enumerate(data):
        if i % 100 == 0:
            print(f"Processing question {i+1}/{len(data)}")
        
        result = calculate_alpha_metrics(question, alpha_range, normalization_stats)
        results.append(result)
    
    # Write results
    output_file = args.output or "alpha_metrics.json"
    print(f"Writing results to {output_file}...")
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Successfully processed {len(results)} questions.")
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()