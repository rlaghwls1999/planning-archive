import json
import os
import csv
from eval_utils import math_equal, strip_string

# Input file paths

inference_files = [
"boxed/boxed_Inference_457836_aime_Qwen3-8B.json",
"boxed/boxed_Inference_457837_aime_Qwen3-8B.json",
"boxed/boxed_Inference_457838_aime_Qwen3-8B.json",
"boxed/boxed_Inference_457839_aime_Qwen3-8B.json",
"boxed/boxed_Inference_457840_aime_Qwen3-8B.json",
"boxed/boxed_Inference_457841_aime_Qwen3-8B.json",
"boxed/boxed_Inference_457842_aime_Qwen3-8B.json",
"boxed/boxed_Inference_457843_aime_Qwen3-8B.json",
"boxed/boxed_Inference_457844_aime_Qwen3-8B.json",
"boxed/boxed_Inference_457845_aime_Qwen3-8B.json",
]

# Create output directory
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

# Collect all accuracy results
all_accuracy_results = []

answer_file = 'aime_answersheet.json'

# Load answer sheet once
with open(answer_file) as f_ans:
    answers = json.load(f_ans)

# Process each inference file (each represents one output per question)
for output_index, inference_file in enumerate(inference_files, 1):
    
    # Load prediction file
    with open(inference_file) as f_pred:
        preds = json.load(f_pred)

    correct = 0
    skipped = 0
    total = min(len(preds), len(answers))
    
    for question_idx, (pred, ans) in enumerate(zip(preds, answers)):
        pred_boxed = pred.get('boxed_content')
        
        # Handle None values
        if pred_boxed is None or ans is None:
            skipped += 1
            is_correct = None
        else:
            # Extract correct answer from AIME answer format
            correct_answer = ans.get('correct_answer') if isinstance(ans, dict) else ans
            
            # Normalize answers for comparison
            pred_boxed_norm = strip_string(pred_boxed)
            answer_norm = strip_string(correct_answer)
            
            is_correct = math_equal(pred_boxed_norm, answer_norm)
            if is_correct:
                correct += 1
        
        # Add to accuracy results (Question, Output_Index, Accuracy)
        all_accuracy_results.append({
            'Question': question_idx + 1,  # 1-based indexing
            'Output_Index': output_index,   # Which inference file (1-10)
            'Accuracy': is_correct
        })

    accuracy = correct / total if total > 0 else 0
    print(f"File: {inference_file}")
    print(f"Accuracy: {accuracy:.2%} ({correct}/{total})")

# Save accuracy results to CSV
csv_file = os.path.join(output_dir, "accuracy_results.csv")
with open(csv_file, 'w', newline='') as f:
    fieldnames = ['Question', 'Output_Index', 'Accuracy']
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(all_accuracy_results)

print(f"\nAccuracy results saved to {csv_file}")
print(f"Total entries: {len(all_accuracy_results)}")
