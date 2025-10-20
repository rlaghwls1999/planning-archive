import json
import sys

# Usage: python perplexity_diff.py standalone.json conditional.json output.json
standalone_file = sys.argv[1]
conditional_file = sys.argv[2]
output_file = sys.argv[3]

with open(standalone_file, 'r', encoding='utf-8') as f:
    standalone_data = json.load(f)

with open(conditional_file, 'r', encoding='utf-8') as f:
    conditional_data = json.load(f)

# Create a new list for the output
diff_data = []
for i, item in enumerate(standalone_data):
    conditional_perplexity = conditional_data[i].get("perplexity", None)
    standalone_perplexity = item.get("perplexity", None)
    if standalone_perplexity is not None and conditional_perplexity is not None:
        perplexity_diff = standalone_perplexity - conditional_perplexity
    else:
        perplexity_diff = None
    # Copy the item and replace perplexity
    new_item = item.copy()
    new_item["perplexity"] = perplexity_diff
    diff_data.append(new_item)

with open(output_file, 'w', encoding='utf-8') as f:
    json.dump(diff_data, f, ensure_ascii=False, indent=2)
    