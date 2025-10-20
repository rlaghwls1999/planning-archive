#!/usr/bin/env python3
"""
Script to combine the specific 10 iteration files (iter1-iter10) into Self-Certainty format.

This script specifically targets the 10 iteration files:
- Inference_MATH-500_Qwen3-8B_iter1.json
- Inference_MATH-500_Qwen3-8B_iter2.json
- ...
- Inference_MATH-500_Qwen3-8B_iter10.json

And ensures each question has exactly 10 outputs (one from each iteration).
"""

import json
import os
import argparse
from collections import defaultdict
from pathlib import Path

def combine_specific_iterations(input_dir, output_file, model_name="qwen/qwen3-8B"):
    """
    Combine the specific 10 iteration files into a single Self-Certainty format file.
    
    Args:
        input_dir: Directory containing the inference files
        output_file: Output file path
        model_name: Name of the model
    """
    
    # Define the specific files we want to process
    target_files = [
"Inference_505426_1_2_3_4_5_6_7_8_9_10_aime_2024_Qwen3-1.7b.json",
"Inference_505426_1_2_3_4_5_6_7_8_9_aime_2024_Qwen3-1.7b.json",
"Inference_505426_1_2_3_4_5_6_7_8_aime_2024_Qwen3-1.7b.json",
"Inference_505426_1_2_3_4_5_6_7_aime_2024_Qwen3-1.7b.json",
"Inference_505426_1_2_3_4_5_6_aime_2024_Qwen3-1.7b.json",
"Inference_505426_1_2_3_4_5_aime_2024_Qwen3-1.7b.json",
"Inference_505426_1_2_3_4_aime_2024_Qwen3-1.7b.json",
"Inference_505426_1_2_3_aime_2024_Qwen3-1.7b.json",
"Inference_505426_1_2_aime_2024_Qwen3-1.7b.json",
"Inference_505426_1_aime_2024_Qwen3-1.7b.json",
    ]
    
    input_path = Path(input_dir)
    
    # Check which files exist
    existing_files = []
    for filename in target_files:
        file_path = input_path / filename
        if file_path.exists():
            existing_files.append(file_path)
        else:
            print(f"Warning: {filename} not found in {input_dir}")
    
    if not existing_files:
        print(f"No target files found in {input_dir}")
        return
    
    print(f"Found {len(existing_files)} target files")
    
    # Sort files by iteration number to ensure correct order
    existing_files.sort(key=lambda x: x.name)
    
    # Dictionary to store responses by prompt
    responses_by_prompt = defaultdict(list)
    
    # Read each iteration file
    for i, file_path in enumerate(existing_files, 1):
        print(f"  Reading {file_path.name} (iteration {i})...")
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # Add responses to the collection
            for item in data:
                if 'prompt' in item and 'content' in item:
                    prompt = item['prompt']
                    content = item['content']
                    responses_by_prompt[prompt].append(content)
            
        except Exception as e:
            print(f"  Error reading {file_path}: {e}")
            continue
    
    # Create the final format
    final_data = []
    
    for prompt, responses in responses_by_prompt.items():
        # Ensure we have exactly 10 responses (one from each iteration)
        if len(responses) == 10:
            final_data.append({
                'model_input': prompt,
                'output': responses,
                'generator': model_name
            })
        else:
            print(f"Warning: Question has {len(responses)} responses instead of 10, skipping...")
    
    # Save the combined file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(final_data, f, indent=2, ensure_ascii=False)
    
    print(f"  Saved {len(final_data)} questions with {sum(len(item['output']) for item in final_data)} total responses to {output_file}")
    
    # Print statistics
    response_counts = [len(item['output']) for item in final_data]
    if response_counts:
        print(f"  Response counts: min={min(response_counts)}, max={max(response_counts)}, avg={sum(response_counts)/len(response_counts):.1f}")
    
    # Verify we have exactly 10 responses per question
    questions_with_10_responses = sum(1 for count in response_counts if count == 10)
    print(f"  Questions with exactly 10 responses: {questions_with_10_responses}/{len(final_data)}")

def main():
    parser = argparse.ArgumentParser(description='Combine specific 10 iteration files into Self-Certainty format')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Directory containing the inference files')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Output file path (default: auto-generated)')
    parser.add_argument('--model_name', type=str, default="qwen/qwen3-8B",
                       help='Model name')
    
    args = parser.parse_args()
    
    combine_specific_iterations(args.input_dir, args.output_file, args.model_name)

if __name__ == "__main__":
    main() 