import json
import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def extract_model_sizes(filename):
    """Extract model sizes from filename."""
    # Pattern: math-results{size}b-confidence{size}-{id}-confidence-borda-power-0.5-10-kl.json
    match = re.search(r'math-results(\d+\.?\d*b)-confidence(\d+\.?\d*)', filename)
    if match:
        results_size = match.group(1)
        confidence_size = match.group(2)
        return results_size, confidence_size
    return None, None

def parse_size_to_number(size_str):
    """Convert size string to number for plotting."""
    if size_str.endswith('b'):
        size_str = size_str[:-1]
        if '.' in size_str:
            return float(size_str)
        else:
            return float(size_str)
    return float(size_str)

def main():
    # Directory containing the result files
    metrictype="perplexity"
    conditioningtype="unconditional"
    results_dir = Path(f"{metrictype}/results/{conditioningtype}")
    
    # Data storage
    data = []
    
    # Process each JSON file
    for json_file in results_dir.glob("*.json"):
        if True:
            try:
                with open(json_file, 'r') as f:
                    result_data = json.load(f)
                
                # Extract model sizes from filename
                results_size, confidence_size = extract_model_sizes(json_file.name)
                
                if results_size and confidence_size:
                    # Convert sizes to numbers for plotting
                    results_num = parse_size_to_number(results_size)
                    confidence_num = parse_size_to_number(confidence_size)
                    
                    # Get accuracy
                    accuracy = result_data.get('oracle_accuracy', 0)
                    
                    data.append({
                        'results_size': results_num,
                        'confidence_size': confidence_num,
                        'accuracy': accuracy,
                        'filename': json_file.name
                    })
                    
                    print(f"Processed: {json_file.name}")
                    print(f"  Results size: {results_size} -> {results_num}")
                    print(f"  Confidence size: {confidence_size} -> {confidence_num}")
                    print(f"  Accuracy: {accuracy}")
                    print()
                    
            except Exception as e:
                print(f"Error processing {json_file}: {e}")
    
    if not data:
        print("No data found!")
        return
    
    # Create the scatter plot
    plt.figure(figsize=(12, 8))
    
    # Create scatter plot with different colors for each results size
    results_sizes = sorted(list(set([d['results_size'] for d in data])))
    colors = ['red', 'blue', 'green', 'orange']
    
    for i, results_size in enumerate(results_sizes):
        subset = [d for d in data if d['results_size'] == results_size]
        x = [d['confidence_size'] for d in subset]
        y = [d['accuracy'] for d in subset]
        
        # Sort by confidence size for proper line connection
        sorted_indices = np.argsort(x)
        x_sorted = [x[j] for j in sorted_indices]
        y_sorted = [y[j] for j in sorted_indices]
        
        # Plot line connecting points
        plt.plot(x_sorted, y_sorted, 
                color=colors[i % len(colors)], 
                alpha=0.5, 
                linewidth=2,
                linestyle='-')
        
        # Plot scatter points
        plt.scatter(x, y, 
                   label=f'Inference Model: {results_size}B', 
                   color=colors[i % len(colors)],
                   s=100, alpha=0.7)
        
        # Add text labels for each point
        for d in subset:
            plt.annotate(f"{d['accuracy']:.3f}", 
                        (d['confidence_size'], d['accuracy']),
                        xytext=(5, 5), textcoords='offset points',
                        fontsize=8, alpha=0.8)
    
    plt.xlabel('Confidence Model Size (billions of parameters)')
    plt.ylabel('Accuracy')
    plt.title(f'MATH500 Evaluation Results: Accuracy vs Confidence Model Size\n [metric: {metrictype}, conditioning: {conditioningtype}]')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Set x-axis to show model sizes clearly
    plt.xticks(sorted(list(set([d['confidence_size'] for d in data]))))
    
    # Add some padding
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(f'MATH500_results_scatter_plot_{metrictype}_{conditioningtype}.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("\nSummary Statistics:")
    print("=" * 50)
    for results_size in results_sizes:
        subset = [d for d in data if d['results_size'] == results_size]
        accuracies = [d['accuracy'] for d in subset]
        print(f"Results Model {results_size}b:")
        for d in subset:
            print(f"  Confidence {d['confidence_size']}b: {d['accuracy']:.3f}")
        print(f"  Average Accuracy: {np.mean(accuracies):.3f}")
        print()

if __name__ == "__main__":
    main()
