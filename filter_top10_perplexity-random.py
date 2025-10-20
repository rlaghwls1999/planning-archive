import json
import random

INPUT_PATH = 'all_results_by_question.json'
OUTPUT_PATH = 'all_results_by_question_top10-random.json'

with open(INPUT_PATH, 'r') as f:
    data = json.load(f)

for qid, qdata in data.items():
    plans = qdata.get('plans', [])
    random.shuffle(plans)
    # Keep only the top 1 randomly
    qdata['plans'] = plans[:10]

with open(OUTPUT_PATH, 'w') as f:
    json.dump(data, f, indent=2)

print(f"Filtered results saved to {OUTPUT_PATH}") 