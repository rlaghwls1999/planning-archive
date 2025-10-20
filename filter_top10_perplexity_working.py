import json
import copy

INPUT_PATH = 'all_results_by_question.json'

with open(INPUT_PATH, 'r') as f:
    data = json.load(f)

for n in range(10, 0, -1):
    filtered_data = copy.deepcopy(data)
    for qid, plans in filtered_data.items():
        sorted_plans = sorted(plans, key=lambda p: p.get('perplexity_difference', float('inf')))
        filtered_data[qid] = sorted_plans[:n]
    output_path = f'all_results_by_question_top{n}.json'
    with open(output_path, 'w') as f:
        json.dump(filtered_data, f, indent=2)
    print(f"Filtered results saved to {output_path}") 