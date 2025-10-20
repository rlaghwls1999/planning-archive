import json
import os
from eval_utils import math_equal, strip_string


# Input file paths
inference_files = [
"boxed/boxed_Inference_459598_MATH-500_planprompt1_gpt4omini.json",
"boxed/boxed_Inference_459187_MATH-500_planprompt1_gpt4omini.json"
]


answer_file = 'boxed/boxed_answer_sheet'

#EDIT THIS TOO
import os
filename = "boxed/boxed_Inference_459393_MATH-500_planprompt1_gpt4omini.json"
basename = os.path.basename(filename)  # 'boxed_Inference_456257_MATH-500_Qwen2.5-Math-7B_GPTPROMPT1.json'
parts = basename.split('_')
target = '_'.join(parts[3:]).replace('.json', '')  # join from the 4th part onward, remove .json


with open(answer_file) as f:
    gt_data = json.load(f)

if isinstance(gt_data, list):
    gt_prompts = [entry['prompt'] for entry in gt_data]
    gt_answers = [entry['boxed_content'] for entry in gt_data]
else:
    gt_prompts = list(gt_data.keys())
    gt_answers = list(gt_data.values())

gt_len = len(gt_answers)


all_predictions = [] 
for file in inference_files:
    with open(file) as f:
        data = json.load(f)
        preds = [entry['boxed_content'] for entry in data]
        all_predictions.append(preds)

any_correct = 0
total_correct = 0
skipped = 0
comparison = []

total = gt_len

for idx in range(gt_len):
    num_correct = 0
    gt_boxed = gt_answers[idx]
    prompt = gt_prompts[idx]
    pred_boxed_list = [preds[idx] if idx < len(preds) else None for preds in all_predictions]
    total_num_answers = len(pred_boxed_list)

    if gt_boxed is None:
        skipped += 1
        comparison.append({
            'prompt': prompt,
            'predicted': pred_boxed_list,
            'answer': gt_boxed,
            'predicted_norms': None,
            'answer_norm': None,
            'math_equal_any': None,
            'anycorrect': None,
            'totalcorrect': None,
            '% correct': None,
        })
        continue
    gt_boxed_norm = strip_string(gt_boxed)
    pred_boxed_norms = [strip_string(p) if p is not None else None for p in pred_boxed_list]

    any_is_correct = any(
        pnorm is not None and math_equal(pnorm, gt_boxed_norm, timeout=True)
        for pnorm in pred_boxed_norms
    )
    if any_is_correct:
        any_correct += 1

    for i, pnorm in enumerate(pred_boxed_norms): 
        if pnorm is not None:
            try:
                result = math_equal(pnorm, gt_boxed_norm, timeout=True)
            except Exception as e:
                print(f"math_equal raised exception for pred_boxed_norms[{i}]: {pnorm} vs gt_boxed_norm: {gt_boxed_norm}. Exception: {e}")
                result = False
            if result:
                num_correct += 1

    comparison.append({
        'prompt': prompt,
        'predicted': pred_boxed_list,
        'answer': gt_boxed,
        'predicted_norms': pred_boxed_norms,
        'answer_norm': gt_boxed_norm,
        'math_equal_any': any_is_correct,
        'any_correct': any_is_correct,
        'num_correct': num_correct,
        '% correct': f"{num_correct / total_num_answers :2%}",
    })

    total_correct += num_correct

total_predictions = sum(len(preds) for preds in all_predictions)
oracle_accuracy = any_correct / total if total > 0 else 0
total_accuracy = total_correct / total_predictions if total_predictions > 0 else 0

result = {
    'inference_files': [os.path.abspath(f) for f in inference_files],
    'answer_file': os.path.abspath(answer_file),
    'total_compared': total,
    'skipped_due_to_none': skipped,
    'problems_with_at_least_one_correct': any_correct,
    'total_correct': total_correct,
    'oracle_accuracy': oracle_accuracy,
    'total_accuracy': total_accuracy,
    'total_number_of_predictions': total_predictions,
    'details': comparison,
}

output_file = f"full_evaluation_results_{target}.json"
with open(output_file, 'w') as f:
    json.dump(result, f, indent=2)

print(f"Oracle Accuracy: {oracle_accuracy:.2%} ({any_correct}/{total})")
print(f"Total Accuracy: {total_accuracy:.2%} ({total_correct}/{total_predictions})")
print(f"Detailed results saved to {output_file}") 