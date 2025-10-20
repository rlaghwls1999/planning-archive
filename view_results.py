#!/usr/bin/env python3
"""
Helper script to view and analyze evaluation results
"""

import json
import os
import sys
from pathlib import Path

def list_available_results():
    """List all available evaluation result files"""
    planning_dir = Path(".")
    result_files = list(planning_dir.glob("full_evaluation_results_*.json"))
    
    print("Available evaluation result files:")
    for i, file in enumerate(result_files, 1):
        print(f"{i}. {file.name}")
    return result_files

def load_results(filename):
    """Load and return the evaluation results from a JSON file"""
    try:
        with open(filename, 'r') as f:
            return json.load(f)
    except FileNotFoundError:
        print(f"Error: File {filename} not found")
        return None
    except json.JSONDecodeError:
        print(f"Error: Invalid JSON in {filename}")
        return None

def display_summary(results):
    """Display a summary of the evaluation results"""
    if not results:
        return
    
    print("\n" + "="*60)
    print("EVALUATION RESULTS SUMMARY")
    print("="*60)
    
    # Basic metrics
    print(f"Answer file: {results.get('answer_file', 'N/A')}")
    print(f"Total problems compared: {results.get('total_compared', 'N/A')}")
    print(f"Skipped due to None: {results.get('skipped_due_to_none', 'N/A')}")
    print(f"Problems with at least one correct: {results.get('problems_with_at_least_one_correct', 'N/A')}")
    print(f"Total correct predictions: {results.get('total_correct', 'N/A')}")
    print(f"Total number of predictions: {results.get('total_number_of_predictions', 'N/A')}")
    
    # Accuracy metrics
    oracle_acc = results.get('oracle_accuracy', 0)
    total_acc = results.get('total_accuracy', 0)
    print(f"\nOracle Accuracy: {oracle_acc:.2%}")
    print(f"Total Accuracy: {total_acc:.2%}")
    
    # Sample of detailed results
    details = results.get('details', [])
    if details:
        print(f"\nSample of detailed results (first 3 problems):")
        for i, detail in enumerate(details[:3]):
            print(f"\nProblem {i+1}:")
            print(f"  Prompt: {detail.get('prompt', 'N/A')[:100]}...")
            print(f"  Answer: {detail.get('answer', 'N/A')}")
            print(f"  Any correct: {detail.get('any_correct', 'N/A')}")
            print(f"  % correct: {detail.get('% correct', 'N/A')}")

def analyze_correct_predictions(results):
    """Analyze which predictions were correct"""
    if not results:
        return
    
    details = results.get('details', [])
    correct_problems = [d for d in details if d.get('any_correct', False)]
    incorrect_problems = [d for d in details if not d.get('any_correct', False)]
    
    print(f"\n" + "="*60)
    print("CORRECT PREDICTIONS ANALYSIS")
    print("="*60)
    print(f"Problems with correct predictions: {len(correct_problems)}")
    print(f"Problems with no correct predictions: {len(incorrect_problems)}")
    
    if correct_problems:
        print(f"\nFirst 3 problems with correct predictions:")
        for i, problem in enumerate(correct_problems[:3]):
            print(f"\nCorrect Problem {i+1}:")
            print(f"  Prompt: {problem.get('prompt', 'N/A')[:100]}...")
            print(f"  Answer: {problem.get('answer', 'N/A')}")
            print(f"  Predictions: {problem.get('predicted', [])}")

def main():
    """Main function to run the results viewer"""
    print("Math500 Evaluation Results Viewer")
    print("="*40)
    
    # List available files
    result_files = list_available_results()
    
    if not result_files:
        print("No evaluation result files found!")
        return
    
    # Ask user which file to view
    try:
        choice = input(f"\nEnter file number (1-{len(result_files)}) or 'all' to view all: ").strip()
        
        if choice.lower() == 'all':
            for file in result_files:
                print(f"\n{'='*80}")
                print(f"VIEWING: {file.name}")
                print(f"{'='*80}")
                results = load_results(file)
                display_summary(results)
                analyze_correct_predictions(results)
        else:
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(result_files):
                selected_file = result_files[choice_idx]
                print(f"\nLoading results from: {selected_file.name}")
                results = load_results(selected_file)
                display_summary(results)
                analyze_correct_predictions(results)
            else:
                print("Invalid choice!")
    except ValueError:
        print("Invalid input! Please enter a number or 'all'")
    except KeyboardInterrupt:
        print("\nExiting...")

if __name__ == "__main__":
    main()

