#!/usr/bin/env python3
"""
Script to combine multiple inference iterations into Self-Certainty format.

This script takes multiple inference files (iter1, iter2, etc.) and combines them
into a single file where each question has multiple responses (one from each iteration).
"""

import json
import os
import argparse
from collections import defaultdict
from pathlib import Path

def combine_inference_iterations(input_dir, output_file, model_name="Qwen/Qwen2.5-7B-Instruct"):
    """
    Combine multiple inference iterations into a single Self-Certainty format file.
    
    Args:
        input_dir: Directory containing inference files
        output_file: Output file path
        model_name: Name of the model
    """
    
    # Find all inference files
    input_path = Path(input_dir)
    inference_files = list(input_path.glob("Inference_*.json"))
    
    if not inference_files:
        print(f"No inference files found in {input_dir}")
        return
    
    print(f"Found {len(inference_files)} inference files")
    
    # Group files by their base name (without iteration number)
    file_groups = defaultdict(list)
    
    for file_path in inference_files:
        filename = file_path.stem
        if filename.startswith("Inference_"):
            base_name = filename[10:]  # Remove "Inference_" prefix
            # Remove iteration suffix if present
            if "_iter" in base_name:
                base_name = base_name.split("_iter")[0]
            file_groups[base_name].append(file_path)
    
    print(f"Grouped into {len(file_groups)} base files")
    
    # Process each group
    for base_name, files in file_groups.items():
        print(f"\nProcessing {base_name} with {len(files)} files...")
        
        # Sort files by iteration number
        files.sort(key=lambda x: x.name)
        
        # Dictionary to store responses by prompt
        responses_by_prompt = defaultdict(list)
        
        # Read each iteration file
        for file_path in files:
            print(f"  Reading {file_path.name}...")
            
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
            final_data.append({
                'model_input': prompt,
                'output': responses,
                'generator': model_name
            })
        
        # Save the combined file
        output_path = output_file if output_file else f"{base_name}-combined.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_data, f, indent=2, ensure_ascii=False)
        
        print(f"  Saved {len(final_data)} questions with {sum(len(item['output']) for item in final_data)} total responses to {output_path}")
        
        # Print some statistics
        response_counts = [len(item['output']) for item in final_data]
        if response_counts:
            print(f"  Response counts: min={min(response_counts)}, max={max(response_counts)}, avg={sum(response_counts)/len(response_counts):.1f}")

def main():
    parser = argparse.ArgumentParser(description='Combine inference iterations into Self-Certainty format')
    parser.add_argument('--input_dir', type=str, required=True,
                       help='Directory containing inference files')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Output file path (default: auto-generated)')
    parser.add_argument('--model_name', type=str, default="Qwen/Qwen2.5-7B-Instruct",
                       help='Model name')
    
    args = parser.parse_args()
    
    combine_inference_iterations(args.input_dir, args.output_file, args.model_name)

if __name__ == "__main__":
    main() 