import pandas as pd
import random

# Load accuracy results from CSV
accuracy_csv_file = 'accuracy_results_math.csv'
accuracy_df = pd.read_csv(accuracy_csv_file)

# Set random seed for reproducibility (optional)
random.seed(42)

# Get unique questions
questions = accuracy_df['Question'].unique()
total_questions = len(questions)

correct = 0
results = []

print(f"Processing {total_questions} questions with random output selection...")

for question_num in questions:
    # Get all possible outputs for this question
    question_data = accuracy_df[accuracy_df['Question'] == question_num]
    
    # Randomly select one output index (1-10)
    random_output_index = random.randint(1, 10)
    
    # Find the accuracy for this question and randomly selected output index
    csv_row = question_data[question_data['Output_Index'] == random_output_index]
    
    if len(csv_row) > 0:
        accuracy_value = csv_row.iloc[0]['Accuracy']
        is_correct = bool(accuracy_value)
        
        if is_correct:
            correct += 1
            
        results.append({
            'question_number': int(question_num),
            'selected_output_index': int(random_output_index),
            'correct': bool(is_correct)
        })
        
        # Debug: Print first few examples
        if question_num <= 5:
            print(f"Question {question_num}: Selected output {random_output_index}, Correct: {is_correct}")
    else:
        print(f"Warning: No data found for Question {question_num}, Output Index {random_output_index}")

accuracy = correct / total_questions if total_questions > 0 else 0

print(f"\nRandom Selection Results:")
print(f"Total questions: {total_questions}")
print(f"Correct: {correct}")
print(f"Accuracy: {accuracy:.2%} ({correct}/{total_questions})")

# Optional: Save results to file
output_file = "random_accuracy_results.json"
import json
with open(output_file, 'w') as f:
    json.dump({
        'accuracy_csv_file': accuracy_csv_file,
        'total_questions': int(total_questions),
        'correct': int(correct),
        'accuracy': float(accuracy),
        'random_seed': 42,
        'details': results
    }, f, indent=2)

print(f"Detailed results saved to {output_file}")
