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
variation = 'new-metrics'
benchmark_type = 'gpqa'
input_directory = current_dir / f"outputs/{variation}/{benchmark_type}/{variation}-metrics-all.json"
output_file_compact = current_dir / f"outputs/{variation}/{benchmark_type}/{variation}-accuracy-compact-all.json"
output_file_full = current_dir / f"outputs/{variation}/{benchmark_type}/{variation}-accuracy-full-all.json"

input_filename = input_directory

with open(input_filename, 'r') as f:
    input_data = json.load(f)


# load in accuracy results 
accuracy_results_filename = "accuracy_results_gpqa.csv"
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
    "seq_length": {"optimization": "max", "results": {}}, 
    "log_likelihood": {"optimization": "max", "results": {}}, 
    "avg_log_likelihood": {"optimization": "max", "results": {}},
    "normalized_log_likelihood": {"optimization": "max", "results": {}},
    "logprob_sum": {"optimization": "max", "results": {}},
    "sequence_entropy": {"optimization": "min", "results": {}},
    "per_token_entropy": {"optimization": "min", "results": {}},
    "normalized_entropy": {"optimization": "min", "results": {}},
    "perplexity": {"optimization": "min", "results": {}},
    "full_string_confidence": {"optimization": "max", "results": {}},
    "average_probability": {"optimization": "max", "results": {}},
    
    # Fullstring metrics (same structure as output metrics)
    "fullstring_seq_length": {"optimization": "max", "results": {}, "metric_type": "fullstring"},
    "fullstring_log_likelihood": {"optimization": "max", "results": {}, "metric_type": "fullstring"},
    "fullstring_avg_log_likelihood": {"optimization": "max", "results": {}, "metric_type": "fullstring"},
    "fullstring_normalized_log_likelihood": {"optimization": "max", "results": {}, "metric_type": "fullstring"},
    "fullstring_logprob_sum": {"optimization": "max", "results": {}, "metric_type": "fullstring"},
    "fullstring_sequence_entropy": {"optimization": "min", "results": {}, "metric_type": "fullstring"},
    "fullstring_per_token_entropy": {"optimization": "min", "results": {}, "metric_type": "fullstring"},
    "fullstring_normalized_entropy": {"optimization": "min", "results": {}, "metric_type": "fullstring"},
    "fullstring_perplexity": {"optimization": "min", "results": {}, "metric_type": "fullstring"},
    "fullstring_full_string_confidence": {"optimization": "max", "results": {}, "metric_type": "fullstring"},
    "fullstring_average_probability": {"optimization": "max", "results": {}, "metric_type": "fullstring"},
    "fullstring_conditional_confidence": {"optimization": "max", "results": {}, "metric_type": "fullstring"},
    
    # Conditional metrics (non-zero only)
    "conditional_p_input_given_output": {"optimization": "max", "results": {}, "metric_type": "conditional"},
    "conditional_p_output_given_input": {"optimization": "max", "results": {}, "metric_type": "conditional"},
    "conditional_log_p_input_given_output": {"optimization": "max", "results": {}, "metric_type": "conditional"},
    "conditional_log_p_output_given_input": {"optimization": "max", "results": {}, "metric_type": "conditional"},
    
    # Masked metrics
    "masked_logprob_sum": {"optimization": "max", "results": {}, "metric_type": "masked"},
    "conditional_masked_logprob_sum": {"optimization": "max", "results": {}, "metric_type": "masked"},
}

'''
        [higher]"log_likelihood": -6145.3359375, 
        [higher]"avg_log_likelihood": -17.508079528808594,
        [higher]"logprob_sum": -1870659584.0,
        [lower]"sequence_entropy": 17.508079528808594,
        [lower]"per_token_entropy": 0.3662325441837311,
        [lower]"normalized_entropy": 0.001043397351168096,
        [lower]"perplexity": 40147852.0,
        [higher]"confidence_list_score": 23.125,
        [higher]"average_probability": 2.463815235387301e-06
'''


# selection and accuracy checking:
## one metric at a time
# for output in data point:
# dictionary.appoend(index, output['log_likelihood'])
# pick index of max log likelihood value
# save question number, max index, max value



for datapoint in input_data:
    question_number = datapoint["question"]
    outputs = datapoint["outputs"]
    fullstring_metrics = datapoint["fullstring_metrics"]
    conditional_metrics = datapoint["conditional_metrics"]
    masked_metrics = datapoint["masked_logprob_sum"]
    input_metrics = datapoint["input"]["metrics"]
    summary_metrics = datapoint["summary"]
    
    for metric_name in metrics_dict.keys():
        metric_values = []
        metric_type = metrics_dict[metric_name].get("metric_type", "output")
        
        if metric_type == "output":
            # Original output metrics
            for idx, output in enumerate(outputs):
                metric_values.append((idx, output[metric_name]))
                
        elif metric_type == "fullstring":
            # Fullstring metrics - remove "fullstring_" prefix to get actual metric name
            actual_metric_name = metric_name.replace("fullstring_", "")
            for idx, fullstring_output in enumerate(fullstring_metrics):
                metric_values.append((idx, fullstring_output[actual_metric_name]))
                
        elif metric_type == "conditional":
            # Conditional metrics - use log probabilities directly (they're always meaningful)
            actual_metric_name = metric_name.replace("conditional_", "")
            for idx, conditional_output in enumerate(conditional_metrics):
                # Use log probabilities directly since they represent the actual conditional probabilities
                metric_values.append((idx, conditional_output[actual_metric_name]))
                    
        elif metric_type == "masked":
            # Masked metrics - handle both masked_logprob_sum and conditional_masked_logprob_sum
            if metric_name == "masked_logprob_sum":
                for idx, masked_value in enumerate(masked_metrics):
                    metric_values.append((idx, masked_value["masked_logprob_sum"]))
            elif metric_name == "conditional_masked_logprob_sum":
                for idx, masked_value in enumerate(masked_metrics):
                    metric_values.append((idx, masked_value["conditional_masked_logprob_sum"]))
                    
        
        # Skip if no valid values found (e.g., all conditional metrics were zero)
        if not metric_values:
            continue
            
        # Filter out non-numeric values to avoid dict comparison errors
        numeric_metric_values = []
        for idx, value in metric_values:
            if isinstance(value, (int, float)) and not (isinstance(value, float) and (value != value)):  # Check for NaN
                numeric_metric_values.append((idx, value))
        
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
# for question number's best_index, check boolean in accuracy_results_gpqa
# append accuracy
