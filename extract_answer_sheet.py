import json
import re
from datasets import load_dataset

def extract_boxed(text):
    results = []
    i = 0
    while i < len(text):
        # Look for \boxed{
        start = text.find(r'\boxed{', i)
        if start == -1:
            break
        # Find the matching closing brace
        brace_count = 0
        j = start + len(r'\boxed{')
        while j < len(text):
            if text[j] == '{':
                brace_count += 1
            elif text[j] == '}':
                if brace_count == 0:
                    break
                brace_count -= 1
            j += 1
        # Extract the content inside \boxed{...}
        results.append(text[start + len(r'\boxed{'):j])
        i = j + 1
    return results


DATASET_NAME = "HuggingfaceH4/MATH-500"
ds = load_dataset(DATASET_NAME)
math500_ds = ds['test']
data = math500_ds

# Extract all boxed expressions from all content fields
all_boxed = []
for item in data:
    prompt = item['problem']
    content = item['solution']
    boxed_items = extract_boxed(content)
    if boxed_items:
        all_boxed.append({
            "prompt": prompt,
            "boxed_content": boxed_items[0]
        })
    else:
        all_boxed.append({
            "prompt":prompt,
            "boxed_content": None
        })

# Save the results to a new file
with open(f"boxed/boxed_answer_sheet", "w", encoding="utf-8") as f:
    json.dump(all_boxed, f, ensure_ascii=False, indent=2) 