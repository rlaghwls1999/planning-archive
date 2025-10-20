import json
import os
from eval_utils import math_equal, strip_string
import re

# Input file paths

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

for inference_file in inference_files:

    answer_file = 'gpqa_answersheet.json'

    # Output file path
    inference_file_name = inference_file.split('/', 1)[1]
    output_file = f"results/gpqa_result_{inference_file_name}"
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
        pred_boxed = pred.get('boxed_content')
        
        # Handle None values
        if pred_boxed is None or ans is None:
            skipped += 1
            comparison.append({
                'index': idx,
                'prompt': None,
                'predicted': None,
                'answer_index': None,
                'answer_value': None,
                'correct': is_correct
            })
            continue
        
        is_correct = gpqa_equal(pred_boxed, ans)
        if is_correct:
            correct += 1
        comparison.append({
            'index': idx,
            'prompt': pred.get('prompt', ''),
            'predicted': pred_boxed,
            'answer_index': ans.get('correct_choice_idx'),
            'answer_value': ans.get('correct_choice_value'),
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