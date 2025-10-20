import json
import re
import argparse
from typing import List, Dict, Any

def extract_boxed_answer(content: str) -> str:
    """Extract the answer from \\boxed{} format."""
    # Look for \boxed{...} pattern
    boxed_pattern = r'\\boxed\{([^}]*)\}'
    match = re.search(boxed_pattern, content)
    if match:
        return match.group(1).strip()
    
    # Look for boxed{...} pattern (without backslash)
    boxed_pattern2 = r'boxed\{([^}]*)\}'
    match = re.search(boxed_pattern2, content)
    if match:
        return match.group(1).strip()
    
    # Look for \boxed{...} pattern with LaTeX
    boxed_pattern3 = r'\\boxed\{([^}]*)\}'
    match = re.search(boxed_pattern3, content)
    if match:
        return match.group(1).strip()
    
    return None

def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison."""
    if answer is None:
        return ""
    
    # Convert to lowercase and remove extra whitespace
    answer = answer.lower().strip()
    
    # Remove LaTeX commands
    answer = re.sub(r'\\[a-zA-Z]+\{[^}]*\}', '', answer)
    answer = re.sub(r'\\[a-zA-Z]+', '', answer)
    
    # Remove math symbols
    answer = re.sub(r'[{}]', '', answer)
    
    # Normalize common variations
    answer = answer.replace('\\', '')
    answer = answer.replace('$', '')
    
    return answer.strip()

def is_correct(predicted: str, correct: str) -> bool:
    """Check if the predicted answer matches the correct answer."""
    if predicted is None or correct is None:
        return False
    
    pred_norm = normalize_answer(predicted)
    correct_norm = normalize_answer(correct)
    
    # Exact match
    if pred_norm == correct_norm:
        return True
    
    # Check if predicted contains the correct answer
    if correct_norm in pred_norm:
        return True
    
    # Check if correct answer contains the predicted answer
    if pred_norm in correct_norm:
        return True
    
    return False

def evaluate_dataset(results_file: str, dataset_name: str) -> Dict[str, Any]:
    """Evaluate results for a specific dataset."""
    print(f"\n{'='*60}")
    print(f"Evaluating {dataset_name}")
    print(f"{'='*60}")
    
    with open(results_file, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    total_questions = len(results)
    correct_answers = 0
    extracted_answers = 0
    evaluation_details = []
    
    for result in results:
        question_idx = result.get('question_idx', 0)
        question = result.get('question', '')
        correct_answer = result.get('correct_answer', '')
        model_output = result.get('content', '')
        
        # Extract boxed answer
        extracted_answer = extract_boxed_answer(model_output)
        if extracted_answer:
            extracted_answers += 1
        
        # Check if correct
        is_correct_answer = is_correct(extracted_answer, correct_answer)
        if is_correct_answer:
            correct_answers += 1
        
        evaluation_details.append({
            'question_idx': question_idx,
            'question': question[:100] + "..." if len(question) > 100 else question,
            'correct_answer': correct_answer,
            'extracted_answer': extracted_answer,
            'is_correct': is_correct_answer,
            'model_output': model_output[:200] + "..." if len(model_output) > 200 else model_output
        })
    
    accuracy = correct_answers / total_questions if total_questions > 0 else 0
    extraction_rate = extracted_answers / total_questions if total_questions > 0 else 0
    
    print(f"Total Questions: {total_questions}")
    print(f"Correct Answers: {correct_answers}")
    print(f"Extracted Answers: {extracted_answers}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Extraction Rate: {extraction_rate:.4f} ({extraction_rate*100:.2f}%)")
    
    # Show some examples
    print(f"\nSample Results:")
    for i, detail in enumerate(evaluation_details[:5]):
        print(f"\nQuestion {i+1}:")
        print(f"  Correct: {detail['correct_answer']}")
        print(f"  Extracted: {detail['extracted_answer']}")
        print(f"  Correct: {detail['is_correct']}")
    
    return {
        'dataset_name': dataset_name,
        'total_questions': total_questions,
        'correct_answers': correct_answers,
        'extracted_answers': extracted_answers,
        'accuracy': accuracy,
        'extraction_rate': extraction_rate,
        'evaluation_details': evaluation_details
    }

def main():
    parser = argparse.ArgumentParser(description='Evaluate model results on GPQA and AIME datasets')
    parser.add_argument('--gpqa_results', type=str, help='Path to GPQA results JSON file')
    parser.add_argument('--aime_results', type=str, help='Path to AIME results JSON file')
    parser.add_argument('--output', type=str, default='evaluation_summary.json', help='Output file for evaluation summary')
    
    args = parser.parse_args()
    
    evaluations = []
    
    if args.gpqa_results:
        try:
            gpqa_eval = evaluate_dataset(args.gpqa_results, 'GPQA')
            evaluations.append(gpqa_eval)
        except Exception as e:
            print(f"Error evaluating GPQA: {e}")
    
    if args.aime_results:
        try:
            aime_eval = evaluate_dataset(args.aime_results, 'AIME')
            evaluations.append(aime_eval)
        except Exception as e:
            print(f"Error evaluating AIME: {e}")
    
    if not evaluations:
        print("No valid results files provided. Use --gpqa_results and/or --aime_results")
        return
    
    # Save evaluation summary
    summary = {
        'evaluations': evaluations,
        'overall_stats': {
            'total_datasets': len(evaluations),
            'total_questions': sum(eval['total_questions'] for eval in evaluations),
            'total_correct': sum(eval['correct_answers'] for eval in evaluations),
            'overall_accuracy': sum(eval['correct_answers'] for eval in evaluations) / sum(eval['total_questions'] for eval in evaluations) if sum(eval['total_questions'] for eval in evaluations) > 0 else 0
        }
    }
    
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*60}")
    print("OVERALL SUMMARY")
    print(f"{'='*60}")
    print(f"Total Datasets: {summary['overall_stats']['total_datasets']}")
    print(f"Total Questions: {summary['overall_stats']['total_questions']}")
    print(f"Total Correct: {summary['overall_stats']['total_correct']}")
    print(f"Overall Accuracy: {summary['overall_stats']['overall_accuracy']:.4f} ({summary['overall_stats']['overall_accuracy']*100:.2f}%)")
    print(f"\nEvaluation summary saved to: {args.output}")

if __name__ == "__main__":
    main() 