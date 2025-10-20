#!/usr/bin/env python3
"""
Create accuracy file for AIME correlation analysis using existing check_singlefile_score_aime.py infrastructure.

This script integrates with your existing AIME accuracy checking setup to create
accuracy data that can be used with the correlation analysis framework.
"""

import json
import pandas as pd
import numpy as np
import os
import sys
import re
from typing import Dict, List, Tuple

# Add the parent directory to path to import eval_utils
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..', '..'))
from eval_utils import math_equal, strip_string

def extract_boxed_answers(text: str) -> List[str]:
    """
    Extract boxed answers from text using regex patterns.
    
    Args:
        text: The full text response
        
    Returns:
        List of extracted boxed answers
    """
    # Pattern to match \boxed{...} content
    boxed_pattern = r'\\boxed\{([^}]+)\}'
    matches = re.findall(boxed_pattern, text)
    return matches

def load_ground_truth_data(answer_file: str) -> List[Dict]:
    """
    Load ground truth data from AIME answer sheet.
    
    Args:
        answer_file: Path to the answer sheet JSON file
        
    Returns:
        List of answer dictionaries with correct_answer field
    """
    with open(answer_file) as f:
        gt_data = json.load(f)
    
    return gt_data

def load_inference_data(inference_file: str) -> List[List[str]]:
    """
    Load inference data from a single AIME inference file.
    
    Args:
        inference_file: Path to the inference JSON file
        
    Returns:
        List of output lists (10 outputs per question)
    """
    with open(inference_file) as f:
        data = json.load(f)
    
    # Extract outputs from each entry
    outputs = []
    for entry in data:
        if 'output' in entry and entry['output']:
            # Handle the case where output is a list of strings - extract boxed answers from each output
            boxed_answers_per_output = []
            for output_text in entry['output']:
                extracted = extract_boxed_answers(output_text)
                if extracted:
                    # Take the last boxed answer from this output
                    boxed_answers_per_output.append(extracted[-1])
                else:
                    boxed_answers_per_output.append("")  # Empty string if no boxed answer found
            outputs.append(boxed_answers_per_output)
        elif 'boxed_answers' in entry and entry['boxed_answers']:
            # Get the last non-empty attempt's answers (take the last answer from the last attempt)
            for attempt in reversed(entry['boxed_answers']):
                if attempt:  # Skip empty attempts
                    outputs.append(attempt)
                    break
            else:
                outputs.append([])
        else:
            outputs.append([])
    
    return outputs

def check_accuracy_for_question_output(question_idx: int, output_idx: int, 
                                     gt_answers: List[Dict], 
                                     all_predictions: List[List[List[str]]]) -> bool:
    """
    Check if a specific output is correct for AIME.
    
    Args:
        question_idx: Question index (0-based)
        output_idx: Output index (0-based, 0-9)
        gt_answers: List of ground truth answer dictionaries
        all_predictions: List of prediction lists from multiple inference files
        
    Returns:
        True if correct, False if incorrect
    """
    if question_idx >= len(gt_answers):
        return False
    
    gt_answer = gt_answers[question_idx]
    if gt_answer is None:
        return False
    
    # Get the correct answer from the ground truth
    correct_answer = gt_answer.get('correct_answer') if isinstance(gt_answer, dict) else gt_answer
    if correct_answer is None:
        return False
    
    # Get the specific prediction for this question and output
    pred_boxed_list = []
    for preds in all_predictions:
        if question_idx < len(preds) and output_idx < len(preds[question_idx]):
            pred_boxed_list.append(preds[question_idx][output_idx])
        else:
            pred_boxed_list.append(None)
    
    # Check each prediction using math_equal function
    for pred_boxed in pred_boxed_list:
        if pred_boxed is not None:
            try:
                pred_boxed_norm = strip_string(pred_boxed)
                correct_answer_norm = strip_string(correct_answer)
                if math_equal(pred_boxed_norm, correct_answer_norm):
                    return True
            except Exception as e:
                print(f"math_equal raised exception: {e}")
                continue
    
    return False

def create_accuracy_file_from_inference_files(inference_files: List[str], 
                                             answer_file: str,
                                             output_file: str = 'accuracy_results_aime.csv') -> pd.DataFrame:
    """
    Create accuracy file from AIME inference files using existing infrastructure.
    
    Args:
        inference_files: List of paths to inference JSON files
        answer_file: Path to answer sheet JSON file
        output_file: Path to save the accuracy CSV file
        
    Returns:
        DataFrame with accuracy data
    """
    print(f"Loading ground truth from {answer_file}...")
    gt_answers = load_ground_truth_data(answer_file)
    print(f"Loaded {len(gt_answers)} ground truth answers")
    
    print(f"Loading inference data from {len(inference_files)} files...")
    all_predictions = []
    for file in inference_files:
        print(f"  Loading {file}...")
        preds = load_inference_data(file)
        all_predictions.append(preds)
        print(f"    Loaded {len(preds)} questions")
    
    print("Creating accuracy data...")
    accuracy_data = []
    
    # For each question and each output (1-10)
    for question_num in range(1, len(gt_answers) + 1):  # 1-based question numbers
        question_idx = question_num - 1  # 0-based index
        
        for output_num in range(1, 11):  # 1-based output numbers
            output_idx = output_num - 1  # 0-based index
            
            # Check accuracy using math_equal function
            is_correct = check_accuracy_for_question_output(
                question_idx, output_idx, gt_answers, all_predictions
            )
            
            accuracy_data.append({
                'Question': question_num,
                'Output_Index': output_num,
                'Accuracy': is_correct
            })
    
    # Create DataFrame and save
    accuracy_df = pd.DataFrame(accuracy_data)
    accuracy_df.to_csv(output_file, index=False)
    
    print(f"Accuracy file saved to {output_file}")
    print(f"Total outputs: {len(accuracy_df)}")
    print(f"Correct outputs: {accuracy_df['Accuracy'].sum()}")
    print(f"Accuracy rate: {accuracy_df['Accuracy'].mean():.3f}")
    
    return accuracy_df

def create_accuracy_file_from_single_inference_file(inference_file: str,
                                                   answer_file: str,
                                                   output_file: str = 'accuracy_results_aime.csv') -> pd.DataFrame:
    """
    Create accuracy file from a single AIME inference file.
    
    Args:
        inference_file: Path to inference JSON file
        answer_file: Path to answer sheet JSON file
        output_file: Path to save the accuracy CSV file
        
    Returns:
        DataFrame with accuracy data
    """
    return create_accuracy_file_from_inference_files([inference_file], answer_file, output_file)

def main():
    """Main function."""
    
    print("AIME ACCURACY FILE CREATION WITH EXISTING INFRASTRUCTURE")
    print("=" * 60)
    
    # Configuration - modify these paths as needed
    answer_file = 'answers_aime2024.json'
    
    # Available inference files
    inference_files_options = [
        '../benchmarks/aime/inference-files/aime-Qwen3-8B-all.json',
        'outputs/confidencelist/aime/processed/aime-processed-all-confidence-borda-power-0.5-10-kl.json',
        'outputs/confidencelist/aime/unprocessed/aime-unprocessed-all-confidence-borda-power-0.5-10-kl.json',
        'outputs/confidencelist/aime/processed/aime-processed-all.json',
        'outputs/confidencelist/aime/unprocessed/aime-unprocessed-all.json'
    ]
    
    print("Available inference files:")
    for i, file in enumerate(inference_files_options):
        if os.path.exists(file):
            print(f"  {i+1}. {file} ✓")
        else:
            print(f"  {i+1}. {file} ✗ (not found)")
    
    print(f"\nAnswer file: {answer_file} {'✓' if os.path.exists(answer_file) else '✗ (not found)'}")
    
    # Check if files exist
    if not os.path.exists(answer_file):
        print(f"\nError: Answer file {answer_file} not found!")
        print("Please update the answer_file path in this script.")
        return
    
    # Get user input
    print("\nSelect inference file(s) to analyze:")
    print("Enter file numbers separated by commas (e.g., '1,2') or 'all' for all files:")
    
    try:
        choice = input("Choice: ").strip()
        
        if choice.lower() == 'all':
            selected_files = [f for f in inference_files_options if os.path.exists(f)]
        else:
            indices = [int(x.strip()) - 1 for x in choice.split(',')]
            selected_files = [inference_files_options[i] for i in indices if 0 <= i < len(inference_files_options)]
        
        if not selected_files:
            print("No valid files selected!")
            return
        
        print(f"\nSelected files:")
        for file in selected_files:
            print(f"  {file}")
        
        # Create accuracy file
        if len(selected_files) == 1:
            accuracy_df = create_accuracy_file_from_single_inference_file(
                selected_files[0], answer_file, 'accuracy_results_aime.csv'
            )
        else:
            accuracy_df = create_accuracy_file_from_inference_files(
                selected_files, answer_file, 'accuracy_results_aime.csv'
            )
        
        print("\n" + "=" * 60)
        print("NEXT STEPS:")
        print("1. Run: python integrate_accuracy_checker.py")
        print("2. Review the correlation analysis results")
        print("=" * 60)
        
    except (ValueError, IndexError) as e:
        print(f"Invalid input: {e}")
        print("Please enter valid file numbers separated by commas.")

if __name__ == "__main__":
    main()
