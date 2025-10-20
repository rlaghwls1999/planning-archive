#!/usr/bin/env python3
"""
Quick script to check the most recent evaluation results
"""

import json
import os
from pathlib import Path

def check_latest_results():
    """Check the most recent evaluation results"""
    planning_dir = Path(".")
    result_files = list(planning_dir.glob("full_evaluation_results_*.json"))
    
    if not result_files:
        print("No evaluation result files found!")
        return
    
    # Get the most recently modified file
    latest_file = max(result_files, key=lambda f: f.stat().st_mtime)
    
    print(f"Checking latest results from: {latest_file.name}")
    print(f"Last modified: {os.path.getmtime(latest_file)}")
    
    try:
        with open(latest_file, 'r') as f:
            results = json.load(f)
        
        # Display key metrics
        print("\n" + "="*50)
        print("QUICK RESULTS SUMMARY")
        print("="*50)
        
        oracle_acc = results.get('oracle_accuracy', 0)
        total_acc = results.get('total_accuracy', 0)
        total_compared = results.get('total_compared', 0)
        any_correct = results.get('problems_with_at_least_one_correct', 0)
        total_correct = results.get('total_correct', 0)
        total_predictions = results.get('total_number_of_predictions', 0)
        
        print(f"Total problems: {total_compared}")
        print(f"Oracle Accuracy: {oracle_acc:.2%} ({any_correct}/{total_compared})")
        print(f"Total Accuracy: {total_acc:.2%} ({total_correct}/{total_predictions})")
        
        # Show a few sample problems
        details = results.get('details', [])
        if details:
            print(f"\nSample problems (first 2):")
            for i, detail in enumerate(details[:2]):
                print(f"\nProblem {i+1}:")
                print(f"  Any correct: {detail.get('any_correct', 'N/A')}")
                print(f"  Answer: {detail.get('answer', 'N/A')}")
                print(f"  Predictions: {detail.get('predicted', [])}")
        
    except Exception as e:
        print(f"Error reading results: {e}")

if __name__ == "__main__":
    check_latest_results()

