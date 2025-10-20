import json
import os
import pandas as pd
from eval_utils import math_equal, strip_string

# Input file paths

'''
file_type = input("Variation: \n")
if not file_type: file_type = "shuffled-letter"
'''

inference_files = [

'outputs/shuffled-word-preserve-boxed/confidence-list/shuffled-word-preserve-boxed-confidence-list-all-confidence-borda-power-0.5-10-kl.json',
'outputs/shuffled-word/confidence-list/math/shuffled-word-confidence-list-all-confidence-borda-power-0.5-10-kl.json',
'outputs/shuffled-sentence-preserve-boxed/confidence-list/shuffled-sentence-preserve-boxed-confidence-list-all-confidence-borda-power-0.5-10-kl.json',
'outputs/shuffled-sentence/confidence-list/math/shuffled-sentence-confidence-list-all-confidence-borda-power-0.5-10-kl.json',
'outputs/shuffled-letter-preserve-boxed/confidence-list/shuffled-letter-preserve-boxed-confidence-list-all-confidence-borda-power-0.5-10-kl.json',
'outputs/shuffled-letter/confidence-list/math/shuffled-letter-confidence-list-all-confidence-borda-power-0.5-10-kl.json',
]


#inference_files = ['outputs/unprocessed/confidencelist/math/confidence-list-math-unprocessed-unconditional-random-voting-10-1758067105.json']

for inference_file in inference_files:

    # Load accuracy results from CSV
    accuracy_csv_file = 'accuracy_results_math.csv'
    
    # Output file path
    # Extract just the filename without the directory path
    inference_file_name = os.path.basename(inference_file)
    inference_file_name_no_extension = os.path.splitext(inference_file_name)[0]
    
    output_file_name = f"results_{inference_file_name_no_extension}.json"
    directory = os.path.dirname(inference_file)
    
    output_file = f"{directory}/{output_file_name}"
    
    # Load accuracy data from CSV
    accuracy_df = pd.read_csv(accuracy_csv_file)
    
    # Load inference file to get prompts and other metadata
    with open(inference_file) as f_pred:
        preds = json.load(f_pred)

    correct = 0
    skipped = 0
    total = len(preds)
    comparison = []
    
    for idx, pred in enumerate(preds):
        # Get the best boxed answer - it's a list, so we need to handle it properly
        best_answers = pred.get('best_boxed_answer', [])
        pred_boxed = best_answers[0] if best_answers else None
        
        # Get accuracy from CSV based on question number and output index
        question_num = idx + 1  # Questions are 1-indexed in CSV
        
        # Use the confidence and index that was already selected by the voting script
        selected_confidence = pred.get('confidence', None)
        confidence_list = pred.get('confidence_list', [])
        
        # The voting script should have set the confidence field to the selected confidence
        # We need to find which index this corresponds to for CSV lookup
        if selected_confidence is not None and confidence_list:
            try:
                selected_confidence_idx = confidence_list.index(selected_confidence)
                output_index = selected_confidence_idx + 1  # Convert to 1-based indexing for CSV
            except ValueError:
                # If selected confidence not found in list, fall back to first output
                output_index = 1
        else:
            output_index = 1  # Fallback to first output
        
        # Find the accuracy for this question and output index
        csv_row = accuracy_df[(accuracy_df['Question'] == question_num) & 
                             (accuracy_df['Output_Index'] == output_index)]
        
        if len(csv_row) == 0:
            skipped += 1
            if idx < 5:
                print(f"Skipped question {question_num} - no CSV data found")
            comparison.append({
                'index': idx,
                'question_number': question_num,
                'selected_output_index': output_index,
                'confidence_scores': confidence_list,
                'selected_confidence': selected_confidence,
                'max_confidence': max(confidence_list) if confidence_list else None,
                'prompt': pred.get('prompt', ''),
                'predicted': pred_boxed,
                'answer': None,
                'predicted_norm': None,
                'answer_norm': None,
                'math_equal': None,
                'correct': None
            })
            continue
        
        accuracy_value = csv_row.iloc[0]['Accuracy']
        is_correct = bool(accuracy_value)
        
        # Debug: Print first few examples
        if idx < 5:
            print(f"\n--- Example {idx} (Question {question_num}) ---")
            print(f"Best boxed answer: {pred_boxed}")
            print(f"Selected confidence: {selected_confidence}")
            print(f"Output index for CSV lookup: {output_index}")
            print(f"Accuracy from CSV: {is_correct}")
        
        if is_correct:
            correct += 1
            
        comparison.append({
            'index': idx,
            'question_number': question_num,
            'selected_output_index': output_index,
            'confidence_scores': confidence_list,
            'selected_confidence': selected_confidence,
            'max_confidence': max(confidence_list) if confidence_list else None,
            'csv_row': {
                'accuracy': bool(csv_row.iloc[0]['Accuracy']),
                'question': int(csv_row.iloc[0]['Question']),
                'output_index': int(csv_row.iloc[0]['Output_Index']),
            },
        })

    accuracy = correct / total if total > 0 else 0

    result = {
        'inference_file': os.path.abspath(inference_file),
        'accuracy_csv_file': os.path.abspath(accuracy_csv_file),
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