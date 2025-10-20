import json
import copy

INPUT_PATH = 'perpdiff_run3_perplexity_results_by_question.json'

with open(INPUT_PATH, 'r') as f:
    data = json.load(f)

for n in range(10, 0, -1):
    filtered_data = copy.deepcopy(data)
    for qid, plans in filtered_data.items():
        # Filter out non-dict items
        dict_plans = [p for p in plans if isinstance(p, dict)]
        sorted_plans = sorted(dict_plans, key=lambda p: p.get('perplexity_difference', float('inf')), reverse=True)
        filtered_data[qid] = sorted_plans[:n]
    output_path = f'perpdiff_run3_perplexity_results_by_question_top{n}.json'
    with open(output_path, 'w') as f:
        json.dump(filtered_data, f, indent=2)
    print(f"Filtered results saved to {output_path}") 