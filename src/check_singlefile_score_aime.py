import json
import os
import csv
from eval_utils import math_equal, strip_string

# Input file paths
inference_files = [
'outputs/confidencelist/aime/processed/confidence-list-aime-processed-unconditional-confidence-borda-power-0.5-10-kl.json'
]

# Create output directory
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

# Collect all accuracy results
all_accuracy_results = []

for inference_file in inference_files:

    answer_file = 'answers_aime2024.json'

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
        # Extract prediction from boxed_answers (take the last non-empty attempt's last answer)
        pred_boxed = None
        if 'boxed_answers' in pred and pred['boxed_answers']:
            # Get the last non-empty attempt's answers
            for attempt in reversed(pred['boxed_answers']):
                if attempt:  # Skip empty attempts
                    pred_boxed = attempt[-1]  # Take the last answer from this attempt
                    break
        
        # Extract answer - the answer data has correct_answer field
        ans_boxed = ans.get('correct_answer') if isinstance(ans, dict) else ans
        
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
                'math_equal': None,
                'correct': None
            })
            continue
        pred_boxed_norm = strip_string(pred_boxed)
        ans_boxed_norm = strip_string(ans_boxed)
        is_correct = math_equal(pred_boxed_norm, ans_boxed_norm)
        if is_correct:
            correct += 1
        comparison.append({
            'index': idx,
            'prompt': pred.get('model_input', ''),
            'predicted': pred_boxed,
            'answer': ans_boxed,
            'predicted_norm': pred_boxed_norm,
            'answer_norm': ans_boxed_norm,
            'math_equal': is_correct,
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
