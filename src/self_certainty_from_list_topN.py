import argparse
import json
import re
from evaluation.eval_utils_padding import extract_answer_from_output
import tqdm

def extract_boxed_answer(output_text):
    """
    Extract the boxed answer from the output text.
    Looks for patterns like \boxed{...} and extracts the content inside.
    """
    # Pattern to match \boxed{...} with various content
    pattern = r'\\boxed\{([^}]*)\}'
    matches = re.findall(pattern, output_text)
    
    if matches:
        # Return the last boxed answer found (usually the final answer)
        return matches[-1].strip()
    return None

def confidence_with_file(filepath, best_N=5):
    with open(filepath, "r") as f:
        data = json.load(f)
    
    # Make item has attribute confidence list, by exmaine data[0]
    if "confidence_list" not in data[0]:
        raise ValueError("The input file does not have confidence_list attribute")
    model_dir = data[0]["generator"]
    to_write = []
    
    best_N = min(best_N, len(data[0]["output"]))
    for index in tqdm.tqdm(range(len(data)), desc="Processing inputs"):
        item = data[index]
        new_item = {k: v for k, v in item.items() if k != "output"}
        all_confidences = item["confidence_list"]
        all_confidences = all_confidences[:best_N]
        outputs = item["output"][:best_N]
        
        allow_filtering_not_completed_answers = False
        if allow_filtering_not_completed_answers:
            for j in range(len(outputs)):
                if extract_answer_from_output(outputs[j], model_dir) is None:
                    all_confidences[j] = -1e9
                    
    
        # Get indices of top N confidence scores
        confidence_with_indices = [(conf, idx) for idx, conf in enumerate(all_confidences)]
        confidence_with_indices.sort(reverse=True)  # Sort by confidence (highest first)
        
        # Get top N outputs and confidences
        top_N_outputs = []
        top_N_confidences = []
        top_N_boxed_answers = []
        
        for conf, idx in confidence_with_indices[:best_N]:
            top_N_outputs.append(outputs[idx])
            top_N_confidences.append(conf)
            
            # Extract boxed answer from this output
            boxed_answer = extract_boxed_answer(outputs[idx])
            top_N_boxed_answers.append(boxed_answer)
        
        new_item["output"] = top_N_outputs
        new_item["confidence_list"] = top_N_confidences
        new_item["boxed_answers"] = top_N_boxed_answers
        to_write.append(new_item)
    
    output_file = input_file.replace(".json", f"-topN-confidence-{best_N}.json")
    print(f"Writing to {output_file}")
    with open(output_file, "w") as f:
        json.dump(to_write, f, indent=4)
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--best_N", type=int, default=4)
    args = parser.parse_args()
    input_file = args.input_file
    confidence_with_file(input_file, best_N=args.best_N)
            
        
    
        
    
    