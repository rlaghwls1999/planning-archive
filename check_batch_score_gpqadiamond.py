import json
import os
import re
# from eval_utils import math_equal, strip_string  # No longer needed

def gpqa_equal(pred, answer):
    """
    pred: str, the model's prediction
    answer: dict, with keys 'correct_choice_idx' (int, 1-based) and 'correct_choice_value' (str)
    Returns True if pred aligns with the answer, False otherwise.
    """
    if not pred or not answer:
        return False

    pred_norm = pred.strip().lower()
    value_norm = str(answer['correct_choice_value']).strip().lower()
    idx = answer['correct_choice_idx']
    idx_str = str(idx)

    # Accept if prediction is exactly the index or \text{idx}
    if pred_norm == idx_str:
        return True
    if re.fullmatch(r"\\text\\s*\{\\s*" + re.escape(idx_str) + r"\\s*\}", pred.strip()):
        return True

    # Accept if "choice X" or "choiceX" appears as a word
    choice_patterns = [
        rf"\bchoice\s*{idx}\b[\W]*",
        rf"\bchoice{idx}\b[\W]*",
        rf"\boption\s*{idx}\b[\W]*",
        rf"\boption{idx}\b[\W]*",
    ]

    for pat in choice_patterns:
        if re.search(pat, pred, re.IGNORECASE):
            return True

    # Accept if value is present (case-insensitive, stripped)
    if value_norm in pred_norm:
        return True

    # Accept if formatted as "{idx}: {value}" (allowing optional whitespace around colon)
    formatted_pattern = rf"\\b{re.escape(idx_str)}\\s*:\\s*{re.escape(value_norm)}\\b"
    if re.search(formatted_pattern, pred_norm, re.IGNORECASE):
        return True

    return False

# Input file paths
inference_files = [
"boxed/boxed_Inference_457836_gpqa_Qwen3-8B.json",
"boxed/boxed_Inference_457837_gpqa_Qwen3-8B.json",
"boxed/boxed_Inference_457838_gpqa_Qwen3-8B.json",
"boxed/boxed_Inference_457839_gpqa_Qwen3-8B.json",
"boxed/boxed_Inference_457840_gpqa_Qwen3-8B.json",
"boxed/boxed_Inference_457841_gpqa_Qwen3-8B.json",
"boxed/boxed_Inference_457842_gpqa_Qwen3-8B.json",
"boxed/boxed_Inference_457843_gpqa_Qwen3-8B.json",
"boxed/boxed_Inference_457844_gpqa_Qwen3-8B.json",
"boxed/boxed_Inference_457845_gpqa_Qwen3-8B.json",
]
answer_file = 'gpqa_answersheet.json'

filename = inference_files[0]
basename = os.path.basename(filename)
parts = basename.split('_')
target = '_'.join(parts[3:]).replace('.json', '')

with open(answer_file) as f:
    gt_data = json.load(f)

if isinstance(gt_data, list):
    gt_prompts = [entry['question'] for entry in gt_data]
    gt_answers = gt_data  # Use the full dict for gpqa_equal
else:
    gt_prompts = list(gt_data.keys())
    gt_answers = list(gt_data.values())

gt_len = len(gt_answers)

all_predictions = []
for file in inference_files:
    with open(file) as f:
        data = json.load(f)
        all_predictions.append(data)  # Keep as list of dicts

any_correct = 0
skipped = 0
total_correct = 0
comparison = []
total = gt_len

total_num_answers = len(all_predictions)

total_predictions = 0
for idx in range(gt_len):
    num_correct = 0
    prompt = gt_prompts[idx]
    gt_answer = gt_answers[idx]
    pred_dicts = [preds[idx] if idx < len(preds) else None for preds in all_predictions]
    pred_boxed_list = [p.get('boxed_content') if p is not None else None for p in pred_dicts]
    total_num_answers = len(pred_boxed_list)

    if gt_answer is None:
        skipped += 1
        comparison.append({
            'index': idx,
            'prompt': prompt,
            'predicted': pred_boxed_list,
            'answer_index': gt_answer.get('correct_choice_idx') if gt_answer else None,
            'answer_value': gt_answer.get('correct_choice_value') if gt_answer else None,
            'correct_list': None,
            'any_correct': None,
            'num_correct': None,
            '% correct': None,
        })
        continue

    correct_list = []
    for pred_boxed in pred_boxed_list:
        is_correct = gpqa_equal(pred_boxed, gt_answer)
        correct_list.append(is_correct)
        if is_correct:
            num_correct += 1
    total_predictions += total_num_answers
    any_is_correct = any(correct_list)
    if any_is_correct:
        any_correct += 1
    total_correct += num_correct

    comparison.append({
        'index': idx,
        'prompt': prompt,
        'predicted': pred_boxed_list,
        'answer_index': gt_answer.get('correct_choice_idx'),
        'answer_value': gt_answer.get('correct_choice_value'),
        'correct_list': correct_list,
        'any_correct': any_is_correct,
        'num_correct': num_correct,
        '% correct': f"{num_correct / total_num_answers :2%}",
    })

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