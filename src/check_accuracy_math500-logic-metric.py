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
variation = 'masked'
#benchmark_type = ''
#input_directory = current_dir / f"outputs/{variation}/{benchmark_type}/{variation}-metrics-all.json"
#output_file_compact = current_dir / f"outputs/{variation}/{benchmark_type}/{variation}-accuracy-compact-all.json"
#output_file_full = current_dir / f"outputs/{variation}/{benchmark_type}/{variation}-accuracy-full-all.json"

input_directory = current_dir / f"outputs/{variation}/{variation}-all.json"
output_file_compact = current_dir / f"outputs/{variation}/{variation}-accuracy-compact-all.json"
output_file_full = current_dir / f"outputs/{variation}/{variation}-accuracy-full-all.json"


input_filename = input_directory

# Check if input directory exists
if not input_directory.exists():
    print(f"Error: Input directory {input_directory} does not exist")
    exit(1)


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


# create dictionary with each metric name as keys
metrics_dict = {
    # Original output metrics
    "logic_metric": {"optimization": "max", "results": {}}, 
}



for datapoint in input_data:
    question_number = datapoint["problem_id"]
    outputs = datapoint["outputs"]
    
    for metric_name in metrics_dict.keys():
        metric_values = []
        metric_type = metrics_dict[metric_name].get("metric_type", "output")
        
        if metric_type == "output":
            # Original output metrics
            for idx, output in enumerate(outputs):
                metric_values.append((idx, output[metric_name]))            
        
        # Skip if no valid values found (e.g., all conditional metrics were zero)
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
    metric_type = metrics_dict[metric_name].get("metric_type", "output")
    
    # All remaining metrics select from outputs, so calculate accuracy
    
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
        "metric_type": metrics_dict[metric_name].get("metric_type", "output"),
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


