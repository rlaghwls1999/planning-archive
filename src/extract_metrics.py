#!/usr/bin/env python3
import json
import csv
import pandas as pd
import numpy as np
from typing import Dict, List, Any

def extract_metrics_from_json(file_path: str) -> List[Dict[str, Any]]:
    """
    Extract metrics from the JSON file and format them for analysis.
    """
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    extracted_data = []
    
    for question_data in data:
        question_num = question_data['question']
        
        # Extract input metrics
        input_metrics = question_data['input']['metrics']
        
        # Extract p(x|y), p(y|x), and p(y) values from the conditional_probabilities section
        conditional_probs = question_data.get('conditional_probabilities', {})
        summary = question_data.get('summary', {})
        p_x_given_y_list = conditional_probs.get('p(x|y)', [])
        p_y_given_x_list = conditional_probs.get('p(y|x)', [])
        p_y_list = conditional_probs.get('p(y)', [])
        avg_p_x_given_y = summary.get('avg_p(x|y)', None)
        avg_p_y_given_x = summary.get('avg_p(y|x)', None)
        avg_p_y = summary.get('avg_p(y)', None)
        
        # Create base record with input metrics and question-level data
        base_record = {
            'question': question_num,
            
            # Input metrics (same for all outputs of this question)
            'input_log_likelihood': input_metrics['log_likelihood'],
            'input_avg_log_likelihood': input_metrics['avg_log_likelihood'],
            'input_cross_entropy': input_metrics['cross_entropy'],
            'input_avg_cross_entropy': input_metrics['avg_cross_entropy'],
            'input_entropy': input_metrics['entropy'],
            'input_avg_probability': input_metrics['average_probability'],
            'input_avg_surprisal': input_metrics['avg_surprisal'],
            'input_perplexity': input_metrics['perplexity'],
            
            # Question-level conditional probabilities
            'avg_p_x_given_y': avg_p_x_given_y,
            'avg_p_y_given_x': avg_p_y_given_x,
            
            # Outputs will be nested here
            'outputs': []
        }
        
        # Extract output metrics for each of the 10 outputs
        outputs = question_data['outputs']
        
        for i, output in enumerate(outputs):
            output_num = i + 1
            output_metrics = output
            
            # Get the corresponding p(x|y) and p(y|x) values for this output
            p_x_given_y = p_x_given_y_list[i] if i < len(p_x_given_y_list) else None
            p_y_given_x = p_y_given_x_list[i] if i < len(p_y_given_x_list) else None
            
            # Calculate log differences
            log_p_x = np.log(input_metrics['average_probability']) if input_metrics['average_probability'] > 0 else float('-inf')
            log_p_y = np.log(output_metrics['average_probability']) if output_metrics['average_probability'] > 0 else float('-inf')
            
            log_p_x_given_y = np.log(p_x_given_y) if p_x_given_y and p_x_given_y > 0 else float('-inf')
            log_p_y_given_x = np.log(p_y_given_x) if p_y_given_x and p_y_given_x > 0 else float('-inf')
            
            log_p_x_minus_log_p_x_given_y = log_p_x - log_p_x_given_y if log_p_x_given_y != float('-inf') else None
            log_p_y_minus_log_p_y_given_x = log_p_y - log_p_y_given_x if log_p_y_given_x != float('-inf') else None
            
            # Create output record
            output_record = {
                'output_num': output_num,
                
                # Output metrics
                'output_log_likelihood': output_metrics['log_likelihood'],
                'output_avg_log_likelihood': output_metrics['avg_log_likelihood'],
                'output_cross_entropy': output_metrics['cross_entropy'],
                'output_avg_cross_entropy': output_metrics['avg_cross_entropy'],
                'output_entropy': output_metrics['entropy'],
                'output_avg_probability': output_metrics['average_probability'],
                'output_avg_surprisal': output_metrics['avg_surprisal'],
                'output_perplexity': output_metrics['perplexity'],
                
                # Conditional probabilities for this specific output
                'p_x_given_y': p_x_given_y,
                'p_y_given_x': p_y_given_x,
                
                # Log probability differences
                'log_p_x': log_p_x,
                'log_p_y': log_p_y,
                'log_p_x_given_y': log_p_x_given_y,
                'log_p_y_given_x': log_p_y_given_x,
                'log_p_x_minus_log_p_x_given_y': log_p_x_minus_log_p_x_given_y,
                'log_p_y_minus_log_p_y_given_x': log_p_y_minus_log_p_y_given_x,
            }
            
            base_record['outputs'].append(output_record)
        
        extracted_data.append(base_record)
    
    return extracted_data

def save_to_json(data: List[Dict[str, Any]], output_file: str):
    """Save extracted data to JSON file."""
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

def save_to_csv(data: List[Dict[str, Any]], output_file: str):
    """Save extracted data to CSV file with flattened structure."""
    if not data:
        return
    
    # Flatten the data for CSV format
    flattened_data = []
    
    for question_record in data:
        question_num = question_record['question']
        
        # Extract input metrics
        input_metrics = {
            'question': question_num,
            'input_log_likelihood': question_record['input_log_likelihood'],
            'input_avg_log_likelihood': question_record['input_avg_log_likelihood'],
            'input_cross_entropy': question_record['input_cross_entropy'],
            'input_avg_cross_entropy': question_record['input_avg_cross_entropy'],
            'input_entropy': question_record['input_entropy'],
            'input_avg_probability': question_record['input_avg_probability'],
            'input_avg_surprisal': question_record['input_avg_surprisal'],
            'input_perplexity': question_record['input_perplexity'],
            'avg_p_x_given_y': question_record['avg_p_x_given_y'],
            'avg_p_y_given_x': question_record['avg_p_y_given_x'],
        }
        
        # Add each output
        for output_record in question_record['outputs']:
            combined_record = {**input_metrics, **output_record}
            flattened_data.append(combined_record)
    
    # Save to CSV
    if flattened_data:
        fieldnames = flattened_data[0].keys()
        
        with open(output_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(flattened_data)

def main():
    import os

    processed_type = "shuffled-word"
    benchmark = "math"

    input_file = f'outputs/{processed_type}/metrics/{benchmark}/{processed_type}-metrics-all.json'
    filename = os.path.splitext(os.path.basename(input_file))[0]
    json_output = f'outputs/{processed_type}/metrics/{benchmark}/extracted_metrics-{filename}.json'
    csv_output = f'outputs/{processed_type}/metrics/{benchmark}/extracted_metrics-{filename}.csv'
    
    print("Extracting metrics from JSON file...")
    extracted_data = extract_metrics_from_json(input_file)
    
    print(f"Extracted {len(extracted_data)} questions")
    print(f"Total outputs: {sum(len(q['outputs']) for q in extracted_data)}")
    
    print(f"Saving to JSON file: {json_output}")
    save_to_json(extracted_data, json_output)
    
    print(f"Saving to CSV file: {csv_output}")
    save_to_csv(extracted_data, csv_output)
    
    print("Done!")
    
    # Print sample of the data structure
    if extracted_data:
        print("\nSample data structure:")
        sample = extracted_data[0]
        print(f"Question {sample['question']}:")
        print(f"  Input log likelihood: {sample['input_log_likelihood']}")
        print(f"  Input entropy: {sample['input_entropy']}")
        print(f"  Number of outputs: {len(sample['outputs'])}")
        print(f"  First output:")
        first_output = sample['outputs'][0]
        print(f"    Output number: {first_output['output_num']}")
        print(f"    Output log likelihood: {first_output['output_log_likelihood']}")
        print(f"    P(x|y): {first_output['p_x_given_y']}")
        print(f"    log p(x) - log p(x|y): {first_output['log_p_x_minus_log_p_x_given_y']}")
        print(f"    log p(y) - log p(y|x): {first_output['log_p_y_minus_log_p_y_given_x']}")

if __name__ == "__main__":
    main()
