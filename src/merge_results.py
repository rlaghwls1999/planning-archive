#!/usr/bin/env python3
"""
Script to merge all conditional math results JSON files into one large file.
Also fixes the example_id to be the actual problem number (1-500).
"""

import json
import os
import glob
import re
from pathlib import Path

def extract_batch_info(filename):
    """
    Extract batch start and end numbers from filename.
    Example: conditional_math-Qwen3-8B-all_batch_0_4_results_552057.json
    Returns: (0, 4)
    """
    match = re.search(r'batch_(\d+)_(\d+)_', filename)
    if match:
        return int(match.group(1)), int(match.group(2))
    return None, None

def merge_json_files(input_dir, output_file):
    """
    Merge all JSON files in the input directory into one output file.
    Each input file should contain a JSON array.
    Fixes example_id to be the actual problem number (1-500).
    """
    # Get all JSON files in the directory
    json_files = glob.glob(os.path.join(input_dir, "*.json"))
    
    # Sort files by batch number to ensure correct ordering
    def sort_key(filename):
        start, end = extract_batch_info(filename)
        return start if start is not None else 0
    
    json_files.sort(key=sort_key)
    
    print(f"Found {len(json_files)} JSON files to merge")
    
    all_results = []
    problem_counter = 1  # Start from problem 1
                                                                                                                                                  
    for i, json_file in enumerate(json_files):
        start_batch, end_batch = extract_batch_info(os.path.basename(json_file))
        print(f"Processing file {i+1}/{len(json_files)}: {os.path.basename(json_file)} (batch {start_batch}-{end_batch})")
        
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            # Check if data is a list
            if isinstance(data, list):
                # Process each item in the batch
                for item in data:
                    # Create a copy of the item
                    new_item = item.copy()
                    
                    # Update the example_id to be the actual problem number
                    new_item["question"] = problem_counter
                    
                    # Also add a problem_number field for clarity
                    new_item["problem_number"] = problem_counter
                    
                    all_results.append(new_item)
                    problem_counter += 1
                
                print(f"  Added {len(data)} items (problems {problem_counter-len(data)}-{problem_counter-1})")
            else:
                print(f"  Warning: {json_file} does not contain a JSON array, skipping")
                
        except json.JSONDecodeError as e:
            print(f"  Error reading {json_file}: {e}")
        except Exception as e:
            print(f"  Unexpected error reading {json_file}: {e}")
    
    # Write the merged results
    print(f"\nWriting merged results to {output_file}")
    print(f"Total problems: {len(all_results)}")
    print(f"Problem range: 1-{len(all_results)}")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    print(f"Successfully merged {len(json_files)} files into {output_file}")
    print(f"Total results: {len(all_results)}")

if __name__ == "__main__":
    # Set paths
    current_dir = Path(__file__).parent
    variation = 'new-metrics'
    #metric_type = int(input('1 for confidence list, 2 for metrics\n'))
    #benchmark_type = input('math, gpqa, aime\n')
    #if metric_type == 1: metric_type = 'confidence-list'
    #elif metric_type == 2: metric_type = 'metrics'
    #input_directory = current_dir / f"outputs/{variation}/{benchmark_type}/batch-files"
    input_directory = current_dir / "outputs/new-metrics/math/masked/batch-files"
    #output_file = current_dir / f"outputs/{variation}/{benchmark_type}/{variation}-metrics-all.json"
    output_file = current_dir / "outputs/new-metrics/math/masked/masked-all.json"


    # Check if input directory exists
    if not input_directory.exists():
        print(f"Error: Input directory {input_directory} does not exist")
        exit(1)
    
    # Merge the files
    merge_json_files(input_directory, output_file)
