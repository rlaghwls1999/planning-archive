import json
import re
import os
from pathlib import Path

def extract_boxed(text):
    """Extract boxed content from text using the existing function."""
    results = []
    i = 0
    while i < len(text):
        # Look for \boxed{
        start = text.find(r'\boxed{', i)
        if start == -1:
            break
        # Find the matching closing brace
        brace_count = 0
        j = start + len(r'\boxed{')
        while j < len(text):
            if text[j] == '{':
                brace_count += 1
            elif text[j] == '}':
                if brace_count == 0:
                    break
                brace_count -= 1
            j += 1
        # Extract the content inside \boxed{...}
        results.append(text[start + len(r'\boxed{'):j])
        i = j + 1
    return results

def parse_perplexity_files(base_dir):
    """Parse through all perplexity files and organize results by question number (1-500)."""

    # Base directory containing the files
    
    
    # Dictionary to store results organized by question number (1-500)
    results_by_question = {}
    
    # Get all the main inference files (without _conditional_perplexity or _standalone_perplexity)
    inference_files = []
    conditional_files = []
    standalone_files = []
    plan_perplexity_files = [
    "Conditional-perplexity_462639_MATH-500_Qwen2.5-Math-7B.json",
    "Conditional-perplexity_462640_MATH-500_Qwen2.5-Math-7B.json",
    "Conditional-perplexity_462641_MATH-500_Qwen2.5-Math-7B.json",
    "Conditional-perplexity_462642_MATH-500_Qwen2.5-Math-7B.json",
    "Conditional-perplexity_462643_MATH-500_Qwen2.5-Math-7B.json",
    "Conditional-perplexity_462644_MATH-500_Qwen2.5-Math-7B.json",
    "Conditional-perplexity_462645_MATH-500_Qwen2.5-Math-7B.json",
    "Conditional-perplexity_462646_MATH-500_Qwen2.5-Math-7B.json",
    "Conditional-perplexity_462647_MATH-500_Qwen2.5-Math-7B.json",
    "Conditional-perplexity_462648_MATH-500_Qwen2.5-Math-7B.json",

    ]
    
    all_plan_perplexities = []
    #load perplexity files
    for i, file in enumerate(plan_perplexity_files):
        with open(file, 'r', encoding='utf-8') as f:
            plan_perplexity_data = json.load(f) 
            all_plan_perplexities.append([entry['plan_perplexity'] for entry in plan_perplexity_data['perplexities']])


    for file in os.listdir(base_dir):
        if file.endswith('.json') and file.startswith('Inference'):
            if '_conditional_perplexity' in file:
                conditional_files.append(file)
            elif '_standalone_perplexity' in file:
                standalone_files.append(file)
            else:
                inference_files.append(file)
    
    print(f"Found {len(inference_files)} main inference files")
    print(f"Found {len(conditional_files)} conditional perplexity files")
    print(f"Found {len(standalone_files)} standalone perplexity files")
    
    # Process each set of files
    for idx, inference_file in enumerate(sorted(inference_files)):
        # Extract prompt number from filename
        prompt_match = re.search(r'GPTPROMPT(\d+)', inference_file)
        if not prompt_match:
            continue
        prompt_num = prompt_match.group(1)
        
        # Find corresponding conditional and standalone files
        conditional_file = None
        standalone_file = None
        
        for cf in conditional_files:
            if f'GPTPROMPT{prompt_num}_conditional_perplexity' in cf:
                conditional_file = cf
                break
                
        for sf in standalone_files:
            if f'GPTPROMPT{prompt_num}_standalone_perplexity' in sf:
                standalone_file = sf
                break
        
        if not conditional_file or not standalone_file:
            print(f"Missing files for prompt {prompt_num}")
            continue
        
        
        # Load the main inference file
        with open(os.path.join(base_dir, inference_file), 'r', encoding='utf-8') as f:
            inference_data = json.load(f)
        
        # Load conditional perplexity file
        with open(os.path.join(base_dir, conditional_file), 'r', encoding='utf-8') as f:
            conditional_data = json.load(f)
        
        # Load standalone perplexity file
        with open(os.path.join(base_dir, standalone_file), 'r', encoding='utf-8') as f:
            standalone_data = json.load(f)

        plan_perplexity_data = all_plan_perplexities[idx]
        
        
        # Process each item in the inference data (questions 1-500)
        for i, item in enumerate(inference_data):
            question_num = i + 1  # Convert to 1-based indexing
            
            if i < len(conditional_data) and i < len(standalone_data):
                # Extract plan file name
                plan_file = item.get("plan_file", "Unknown")
                
                # Get conditional perplexity
                conditional_perplexity = conditional_data[i].get("perplexity", None)
                
                # Get standalone perplexity
                standalone_perplexity = standalone_data[i].get("perplexity", None)

                plan_perplexity = plan_perplexity_data[i]
                
                # Extract boxed content from the response
                content = item.get("content", "")
                boxed_items = extract_boxed(content)
                boxed_content = boxed_items[0] if boxed_items else "No boxed content found"
                
                # Store the result under this question number
                if question_num not in results_by_question:
                    results_by_question[question_num] = []
                
                result = {
                    "prompt_type": f"GPTPROMPT{prompt_num}",
                    "plan_file": plan_file,
                    "conditional_perplexity": conditional_perplexity,
                    "standalone_perplexity": standalone_perplexity,
                    "plan_perplexity": plan_perplexity,
                    "boxed_content": boxed_content,
                }
                
                results_by_question[question_num].append(result)
    
    return results_by_question

def save_results_to_json(results_by_question, filename):
    """Save results organized by question number to JSON file."""
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(results_by_question, f, ensure_ascii=False, indent=2)
    
    print(f"Results saved to {filename}")

def save_results_to_csv(results_by_question, filename):
    """Save results organized by question number to CSV file."""
    import csv
    
    with open(filename, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['question_num', 'prompt_type', 'plan_file', 'conditional_perplexity', 'standalone_perplexity', 'boxed_content']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for question_num in sorted(results_by_question.keys(), key=int):
            for result in results_by_question[question_num]:
                row = {
                    'question_num': question_num,
                    'prompt_type': result['prompt_type'],
                    'plan_file': result['plan_file'],
                    'conditional_perplexity': result['conditional_perplexity'],
                    'standalone_perplexity': result['standalone_perplexity'],
                    'boxed_content': result['boxed_content']
                }
                writer.writerow(row)
    
    print(f"Results saved to {filename}")

def print_question_summary(results_by_question):
    """Print a summary of the results organized by question number."""
    print(f"\n=== RESULTS BY QUESTION NUMBER ===")
    print(f"Total questions processed: {len(results_by_question)}")
    
    # Show first few questions as examples
    for question_num in sorted(results_by_question.keys(), key=int)[:5]:
        results = results_by_question[question_num]
        print(f"\n--- QUESTION {question_num} ---")
        print(f"  Number of prompt types: {len(results)}")
        
        # Show first few results as examples
        for i, result in enumerate(results[:2]):
            print(f"    {result['prompt_type']}:")
            print(f"      Plan File: {result['plan_file']}")
            print(f"      Conditional Perplexity: {result['conditional_perplexity']}")
            print(f"      Standalone Perplexity: {result['standalone_perplexity']}")
            print(f"      Boxed Content: {result['boxed_content']}")
        
        if len(results) > 2:
            print(f"    ... and {len(results) - 2} more prompt types")

if __name__ == "__main__":
    # Parse all files
    BASE_NAME = "run3"
    results_by_question = parse_perplexity_files(f"{BASE_NAME}")
    
    # Print summary
    print_question_summary(results_by_question)
    
    # Save results in both formats
    save_results_to_json(results_by_question, f"{BASE_NAME}_perplexity_results_by_question.json")
    save_results_to_csv(results_by_question, f"{BASE_NAME}_perplexity_results_by_question.csv")