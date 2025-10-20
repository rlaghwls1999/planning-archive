'''
10 outputs per question. 
Many metrics per output

Pick one output index for all problems, based on metric 1.
Pick one output index based on metric 2.
and so on for all metrics.

Load in accuracy results from csv file.
Check if output index is correct. 
Return total accuracy.

'''
import json
import csv
from pathlib import Path

current_dir = Path(__file__).parent
#variation = 'new-metrics'
#benchmark_type = 'math'
#input_directory = current_dir / f"outputs/{variation}/{benchmark_type}/0.6B/0.6B-all.json"
#output_file_compact = current_dir / f"outputs/{variation}/{benchmark_type}/0.6B/0.6B-accuracy-compact-all.json"
#output_file_full = current_dir / f"outputs/{variation}/{benchmark_type}/0.6B/0.6B-accuracy-full-all.json"

input_directory = "outputs/new-metrics/8B-0.6B.json"
output_file_compact = "outputs/new-metrics/math/8B-0.6B_results_compact.json"
output_file_full = "outputs/new-metrics/math/8B-0.6B_results_full.json"
#output_file_full = current_dir / f"outputs/{variation}/{benchmark_type}/0.6B/0.6B-accuracy-full-all.json"



input_filename = input_directory

'''
# Check if input directory exists
if not input_directory.exists():
    print(f"Error: Input directory {input_directory} does not exist")
    exit(1)
'''

# load file to check
with open(input_filename, 'r') as f:
    input_data = json.load(f)


# load in accuracy results 
accuracy_results_filename = "accuracy_results_math.csv"
with open(accuracy_results_filename, 'r') as f:
    reader = csv.DictReader(f)
    accuracy_data = list(reader)

accuracy_lookup = {}
for row in accuracy_data:
    key = (int(row['Question']), int(row['Output_Index']))
    accuracy_lookup[key] = row['Accuracy']=='True'


# Extract all available metrics from all sources to build metrics_dict dynamically
all_metrics = set()

# Get metrics from outputs
if "outputs" in input_data[0] and len(input_data[0]["outputs"]) > 0:
    output_metrics = list(input_data[0]["outputs"][0].keys())
    all_metrics.update(output_metrics)
    print(f"Found {len(output_metrics)} output metrics: {output_metrics}")

# Get metrics from conditional_metrics
if "conditional_metrics" in input_data[0] and len(input_data[0]["conditional_metrics"]) > 0:
    conditional_metrics = list(input_data[0]["conditional_metrics"][0].keys())
    all_metrics.update(conditional_metrics)
    print(f"Found {len(conditional_metrics)} conditional metrics: {conditional_metrics}")

# Get metrics from masked_logprob_sum
if "masked_logprob_sum" in input_data[0] and len(input_data[0]["masked_logprob_sum"]) > 0:
    masked_metrics = list(input_data[0]["masked_logprob_sum"][0].keys())
    all_metrics.update(masked_metrics)
    print(f"Found {len(masked_metrics)} masked logprob metrics: {masked_metrics}")

all_metrics = list(all_metrics)

# Define optimization direction for each metric type
# Higher is better: likelihood, confidence, probability metrics
# Lower is better: entropy, perplexity metrics
optimization_map = {
    # Output metrics
    "seq_length": "max",
    "log_likelihood": "max", 
    "avg_log_likelihood": "max",
    "normalized_log_likelihood": "max",
    "logprob_sum": "max",
    "sequence_entropy": "min",
    "per_token_entropy": "min", 
    "normalized_entropy": "min",
    "perplexity": "min",
    "full_string_confidence": "max",
    "average_probability": "max",
    "conditional_confidence": "max",
    
    # Conditional metrics
    "log_p_input_given_output": "max",
    "log_p_output_given_input": "max",
    
    # Masked logprob metrics
    "masked_logprob_sum": "max",
    "conditional_masked_logprob_sum": "max"
}

# Create metrics_dict with all available metrics
metrics_dict = {}
for metric in all_metrics:
    optimization = optimization_map.get(metric, "max")  # Default to max if not specified
    metrics_dict[metric] = {"optimization": optimization, "results": {}}

print(f"Total {len(all_metrics)} metrics found: {all_metrics}")



for datapoint in input_data:
    question_number = datapoint["question"]
    
    for metric_name in metrics_dict.keys():
        metric_values = []
        
        # Check outputs
        if "outputs" in datapoint and len(datapoint["outputs"]) > 0:
            for idx, output in enumerate(datapoint["outputs"]):
                if metric_name in output:
                    metric_values.append((idx, output[metric_name]))
        
        # Check conditional_metrics
        if "conditional_metrics" in datapoint and len(datapoint["conditional_metrics"]) > 0:
            for idx, conditional in enumerate(datapoint["conditional_metrics"]):
                if metric_name in conditional:
                    metric_values.append((idx, conditional[metric_name]))
        
        # Check masked_logprob_sum
        if "masked_logprob_sum" in datapoint and len(datapoint["masked_logprob_sum"]) > 0:
            for idx, masked in enumerate(datapoint["masked_logprob_sum"]):
                if metric_name in masked:
                    metric_values.append((idx, masked[metric_name]))
                    
        
        # Skip if no valid values found (e.g., metric not present in this datapoint)
        if not metric_values:
            continue
            
        # Filter out non-numeric values to avoid dict comparison errors
        numeric_metric_values = []
        for idx, value in metric_values:
            if isinstance(value, (int, float)) and not (isinstance(value, float) and (value != value)):  # Check for NaN
                numeric_metric_values.append((idx, value))
        
        # Skip if no valid numeric values found
        if not numeric_metric_values:
            continue
            
        if metrics_dict[metric_name]["optimization"] == "max": 
            best_idx, best_value = max(numeric_metric_values, key=lambda x:x[1])
        else: 
            best_idx, best_value = min(numeric_metric_values, key=lambda x:x[1])

        metrics_dict[metric_name]["results"][question_number] = {
            "best_index": best_idx,
            "best_value": best_value
        }

print(list(metrics_dict.items())[:1])


for metric_name in metrics_dict.keys():
    correct_count = 0
    total_count = 0
    
    # All metrics select from outputs, so calculate accuracy
    
    for question_num, result in metrics_dict[metric_name]["results"].items():
        selected_index = result["best_index"]
        is_correct = accuracy_lookup.get((question_num, selected_index + 1), False)
        if is_correct: correct_count += 1
        total_count += 1
    
    # Only calculate accuracy if we have results for this metric
    if total_count > 0:
        metrics_dict[metric_name]['accuracy'] = correct_count / total_count
        metrics_dict[metric_name]['total_questions'] = total_count
    else:
        metrics_dict[metric_name]['accuracy'] = 0.0
        metrics_dict[metric_name]['total_questions'] = 0 




compact_results = {}
for metric_name in metrics_dict.keys():
    compact_results[metric_name] = {
        "accuracy": metrics_dict[metric_name]['accuracy'],
        "optimization": metrics_dict[metric_name]["optimization"]
    }


with open(output_file_compact, 'w') as f:
    json.dump(compact_results, f, indent=2)
print(f"saved to {output_file_compact}")



with open(output_file_full, 'w') as f:
    json.dump(metrics_dict, f, indent=2)
print(f"saved to {output_file_full}")

# iterate through metrics in metrics_dict
# iterate through question number
# for question number's best_index, check boolean in accuracy_results_math
# append accuracy


