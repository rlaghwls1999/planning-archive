import matplotlib.pyplot as plt
import numpy as np
import re

# PASTE YOUR ACCURACY TEXT HERE
text_input = """Accuracy: 69.20% (346/500)
Detailed results saved to results/result_boxed_Inference_456886_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Accuracy: 68.40% (342/500)
Detailed results saved to results/result_boxed_Inference_456887_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Accuracy: 70.00% (350/500)
Detailed results saved to results/result_boxed_Inference_456888_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Accuracy: 67.80% (339/500)
Detailed results saved to results/result_boxed_Inference_456889_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Accuracy: 69.00% (345/500)
Detailed results saved to results/result_boxed_Inference_456890_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Accuracy: 67.20% (336/500)
Detailed results saved to results/result_boxed_Inference_456891_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Accuracy: 68.40% (342/500)
Detailed results saved to results/result_boxed_Inference_456892_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Accuracy: 68.60% (343/500)
Detailed results saved to results/result_boxed_Inference_456893_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Accuracy: 66.60% (333/500)
Detailed results saved to results/result_boxed_Inference_456894_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Accuracy: 68.40% (342/500)
Detailed results saved to results/result_boxed_Inference_456895_MATH-500_Qwen2.5-Math-7B-Instruct_QWENPROMPT1.json

Oracle Accuracy: 88.60% (443/500)
Total Accuracy: 68.36% (3418/5000)"""

def parse_accuracy_data(text_input):
    """Parse accuracy data from text input."""
    accuracies = []
    correct_counts = []
    oracle_accuracy = None
    oracle_correct = None
    total_accuracy = None
    total_correct = None
    
    lines = text_input.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        
        # Parse iteration accuracy lines
        if line.startswith('Accuracy:'):
            acc_match = re.search(r'Accuracy: ([\d.]+)% \((\d+)/(\d+)\)', line)
            if acc_match:
                accuracy = float(acc_match.group(1))
                correct = int(acc_match.group(2))
                accuracies.append(accuracy)
                correct_counts.append(correct)
        
        # Parse Oracle accuracy
        elif line.startswith('Oracle Accuracy:'):
            oracle_match = re.search(r'Oracle Accuracy: ([\d.]+)% \((\d+)/(\d+)\)', line)
            if oracle_match:
                oracle_accuracy = float(oracle_match.group(1))
                oracle_correct = int(oracle_match.group(2))
        
        # Parse Total accuracy
        elif line.startswith('Total Accuracy:'):
            total_match = re.search(r'Total Accuracy: ([\d.]+)% \((\d+)/(\d+)\)', line)
            if total_match:
                total_accuracy = float(total_match.group(1))
                total_correct = int(total_match.group(2))
    
    # Assign iteration numbers 1-10 in order
    iterations = list(range(1, len(accuracies) + 1))
    
    return {
        'iterations': iterations,
        'accuracies': accuracies,
        'correct_counts': correct_counts,
        'oracle_accuracy': oracle_accuracy,
        'oracle_correct': oracle_correct,
        'total_accuracy': total_accuracy,
        'total_correct': total_correct
    }

def create_accuracy_plots(data):
    """Create the two accuracy plots from parsed data."""
    iterations = data['iterations']
    accuracies = data['accuracies']
    correct_counts = data['correct_counts']
    oracle_accuracy = data['oracle_accuracy']
    oracle_correct = data['oracle_correct']
    total_accuracy = data['total_accuracy']
    total_correct = data['total_correct']
    
    # Set up the style
    plt.style.use('default')
    plt.rcParams['font.size'] = 12

    # First plot: Accuracy by Iteration
    plt.figure(figsize=(12, 8))
    bars = plt.bar(iterations, accuracies, color='skyblue', edgecolor='navy', alpha=0.7)
    plt.xlabel('Iterations', fontsize=14, fontweight='bold')
    plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    plt.title('Accuracy by Iteration', fontsize=16, fontweight='bold')
    plt.ylim(0, 100)
    plt.xticks(iterations)
    plt.grid(axis='y', alpha=0.3)

    # Add value labels inside the bars near the x-axis
    for i, (bar, acc, correct) in enumerate(zip(bars, accuracies, correct_counts)):
        height = bar.get_height()
        # Position text inside the bar, near the bottom
        plt.text(bar.get_x() + bar.get_width()/2., height * 0.1,
                 f'{correct}/500',
                 ha='center', va='bottom', fontsize=10, fontweight='bold', color='white')
        # Position accuracy percentage at the top
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{acc:.1f}%',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout()
    plt.savefig('plots/accuracy_by_iteration.png', dpi=300, bbox_inches='tight')
    plt.show()

    # Second plot: Oracle accuracy
    if oracle_accuracy is not None:
        plt.figure(figsize=(8, 8))
        bars2 = plt.bar(['Oracle'], [oracle_accuracy], color='gold', edgecolor='darkred', alpha=0.7)
        plt.xlabel('Accuracy Type', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
        plt.title('Oracle Accuracy', fontsize=16, fontweight='bold')
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3)

        # Add value labels inside the bar near the x-axis
        bar = bars2[0]
        height = bar.get_height()
        # Position text inside the bar, near the bottom
        plt.text(bar.get_x() + bar.get_width()/2., height * 0.1,
                 f'{oracle_correct}/500',
                 ha='center', va='bottom', fontsize=12, fontweight='bold', color='white')
        # Position accuracy percentage at the top
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{oracle_accuracy:.1f}%',
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.savefig('plots/oracle_accuracy.png', dpi=300, bbox_inches='tight')
        plt.show()

    # Third plot: Total accuracy
    if total_accuracy is not None:
        plt.figure(figsize=(8, 8))
        bars3 = plt.bar(['Total'], [total_accuracy], color='lightcoral', edgecolor='darkred', alpha=0.7)
        plt.xlabel('Accuracy Type', fontsize=14, fontweight='bold')
        plt.ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
        plt.title('Total Accuracy', fontsize=16, fontweight='bold')
        plt.ylim(0, 100)
        plt.grid(axis='y', alpha=0.3)

        # Add value labels inside the bar near the x-axis
        bar = bars3[0]
        height = bar.get_height()
        # Position text inside the bar, near the bottom
        plt.text(bar.get_x() + bar.get_width()/2., height * 0.1,
                 f'{total_correct}/5000',
                 ha='center', va='bottom', fontsize=12, fontweight='bold', color='white')
        # Position accuracy percentage at the top
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                 f'{total_accuracy:.2f}%',
                 ha='center', va='bottom', fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.savefig('plots/total_accuracy.png', dpi=300, bbox_inches='tight')
        plt.show()

    print("Graphs have been saved as:")
    print("- accuracy_by_iteration.png")
    print("- oracle_accuracy.png")
    print("- total_accuracy.png")

# Parse the data and create plots
print("Parsing accuracy data...")
data = parse_accuracy_data(text_input)

print("\nParsed data:")
print(f"Iterations: {data['iterations']}")
print(f"Accuracies: {data['accuracies']}")
print(f"Correct counts: {data['correct_counts']}")
print(f"Oracle accuracy: {data['oracle_accuracy']}% ({data['oracle_correct']}/500)")
print(f"Total accuracy: {data['total_accuracy']}% ({data['total_correct']}/5000)")

print("\nCreating plots...")
create_accuracy_plots(data) 