#!/usr/bin/env python3
"""
Script to subtract extracted_metrics values from 8B-all.json values.
Takes two JSON files and returns the differences in the same format as 8B-all.json.
"""

import json
import argparse
import sys
from typing import Dict, Any, List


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




def subtract_metrics(metric1: float, metric2: float) -> float:
    """Subtract metric2 from metric1."""
    return metric1 - metric2


def process_question(file1: Dict[str, Any], file2: Dict[str, Any]) -> Dict[str, Any]:
    """Process a single question and subtract metrics."""
    result = {
        "question": file1["question"],
        "input": file1["input"].copy(),  # Keep input as-is, no processing
        "outputs": []
    }
    
    # Process output metrics
    if "outputs" in file1 and "outputs" in file2:
        for i, output_8b in enumerate(file1["outputs"]):
            if i < len(file2["outputs"]):
                output_extracted = file2["outputs"][i]
                output_result = output_8b.copy()
                
                # Subtract matching numeric metrics
                for key, value in output_extracted.items():
                    if isinstance(value, (int, float)) and key in output_result:
                        if isinstance(output_result[key], (int, float)):
                            output_result[key] = subtract_metrics(output_result[key], value)
                
                result["outputs"].append(output_result)
            else:
                # If no corresponding extracted output, keep original
                result["outputs"].append(output_8b.copy())
    
    # Process conditional metrics
    if "conditional_metrics" in file1 and "conditional_metrics" in file2:
        result["conditional_metrics"] = []
        for i, cond_8b in enumerate(file1["conditional_metrics"]):
            if i < len(file2["conditional_metrics"]):
                cond_extracted = file2["conditional_metrics"][i]
                cond_result = cond_8b.copy()
                
                # Subtract matching numeric metrics
                for key, value in cond_extracted.items():
                    if isinstance(value, (int, float)) and key in cond_result:
                        if isinstance(cond_result[key], (int, float)):
                            cond_result[key] = subtract_metrics(cond_result[key], value)
                
                result["conditional_metrics"].append(cond_result)
            else:
                # If no corresponding extracted conditional metric, keep original
                result["conditional_metrics"].append(cond_8b.copy())
    
    # Process masked logprob sum
    if "masked_logprob_sum" in file1 and "masked_logprob_sum" in file2:
        result["masked_logprob_sum"] = []
        for i, masked_8b in enumerate(file1["masked_logprob_sum"]):
            if i < len(file2["masked_logprob_sum"]):
                masked_extracted = file2["masked_logprob_sum"][i]
                masked_result = masked_8b.copy()
                #print(f"masked_result: {masked_result}")

                # Subtract matching numeric metrics
                for key, value in masked_extracted.items():
                    if isinstance(value, (int, float)) and key in masked_result:
                        if isinstance(masked_result[key], (int, float)):
                            #print(f"value: {value}")
                            print(f"masked_result[key] before: {masked_result[key]}")
                            masked_result[key] = subtract_metrics(masked_result[key], value)
                            print(f"masked_result[key] after: {masked_result[key]}")
                            #print(f"masked_result[key], value: {masked_result[key]}, {value}")
                            
                result["masked_logprob_sum"].append(masked_result)
                #print(f"success: {masked_result}")
            else:
                # If no corresponding extracted masked logprob, keep original
                result["masked_logprob_sum"].append(masked_8b.copy())
                #print(f"failed: {masked_result}")
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Subtract extracted_metrics values from 8B-all.json values"
    )
    parser.add_argument(
        "--file1", 
        help="Path to the 8B-all.json file"
    )
    parser.add_argument(
        "--file2", 
        help="Path to the extracted_metrics JSON file"
    )
    parser.add_argument(
        "-o", "--output", 
        help="Output file path (default: differences.json)"
    )
    
    args = parser.parse_args()
    
    # Load the JSON files
    print(f"Loading {args.file1}...")
    data_file1 = load_json_file(args.file1)
    
    print(f"Loading {args.file2}...")
    data_file2 = load_json_file(args.file2)
    
    # Process each question
    print("Processing questions...")
    results = []
    
    for i, question_8b in enumerate(data_file1):
        if i < len(data_file2):
            question_extracted = data_file2[i]
            result = process_question(question_8b, question_extracted)
            results.append(result)
        else:
            # If no corresponding extracted question, keep original
            results.append(question_8b.copy())
    
    # Write results
    output_file = args.output or "differences.json"
    print(f"Writing results to {output_file}...")
    
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Successfully processed {len(results)} questions.")
    print(f"Results saved to {output_file}")


if __name__ == "__main__":
    main()
