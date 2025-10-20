import json
import os
import csv
from eval_utils import math_equal, strip_string
import re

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
    if re.fullmatch(r"\\text\s*\{\s*" + re.escape(idx_str) + r"\s*\}", pred.strip()):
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
    formatted_pattern = rf"\b{re.escape(idx_str)}\s*:\s*{re.escape(value_norm)}\b"
    if re.search(formatted_pattern, pred_norm, re.IGNORECASE):
        return True

    return False

# Input file paths
inference_files = [
"outputs/confidencelist/gpqa/unprocessed/confidence-list-gpqa-unprocessed-unconditional-confidence-borda-power-0.5-10-kl.json"
]

# Create output directory
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

# Collect all accuracy results
all_accuracy_results = []


for inference_file in inference_files:

    answer_file = 'answers_gpqa.json'

    # Output file path
    inference_file_name = inference_file.split('/', 1)[1]
    output_file = f"results/result_{inference_file_name}"
    output_dir = os.path.dirname(output_file)
    os.makedirs(output_dir, exist_ok=True)

    # Load files
    with open(inference_file) as f_pred, open(answer_file) as f_ans:
        preds = json.load(f_pred)
        answers = json.load(f_ans)

    correct = 0
    skipped = 0
    total = min(len(preds), len(answers))
    comparison = []
    for idx, (pred, ans) in enumerate(zip(preds, answers)):
        # Extract prediction from boxed_answers (take the last attempt's last answer)
        pred_boxed = None
        if 'boxed_answers' in pred and pred['boxed_answers']:
            # Get the last attempt's answers
            last_attempt = pred['boxed_answers'][-1]
            if last_attempt:
                pred_boxed = last_attempt[-1]  # Take the last answer from the last attempt
        
        # Extract answer - the answer data has correct_choice_idx and correct_choice_value
        ans_boxed = ans  # The entire answer object contains the correct choice info
        
        # Handle None values
        if pred_boxed is None or ans_boxed is None:
            skipped += 1
            comparison.append({
                'index': idx,
                'prompt': pred.get('model_input', ''),
                'predicted': pred_boxed,
                'answer': ans_boxed,
                'predicted_norm': None,
                'answer_norm': None,
                'gpqa_equal': None,
                'correct': None
            })
            continue
        pred_boxed_norm = strip_string(pred_boxed)
        ans_boxed_norm = strip_string(ans_boxed)
        is_correct = gpqa_equal(pred_boxed, ans_boxed)
        if is_correct:
            correct += 1
        comparison.append({
            'index': idx,
            'prompt': pred.get('model_input', ''),
            'predicted': pred_boxed,
            'answer': ans_boxed,
            'predicted_norm': pred_boxed_norm,
            'answer_norm': ans_boxed_norm,
            'gpqa_equal': is_correct,
            'correct': is_correct
        })

    accuracy = correct / total if total > 0 else 0

    result = {
        'inference_file': os.path.abspath(inference_file),
        'answer_file': os.path.abspath(answer_file),
        'total_compared': total,
        'skipped_due_to_none': skipped,
        'correct': correct,
        'accuracy': accuracy,
        'details': comparison
    }

    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"Accuracy: {accuracy:.2%} ({correct}/{total})")
    print(f"Detailed results saved to {output_file}") 