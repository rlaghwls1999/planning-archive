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

# Load the input JSON file
# You can specify the file path here or pass it as a command line argument
import sys

if len(sys.argv) > 1:
    INPUT_FILE = sys.argv[1]
else:
    # Default file - you can change this or specify via command line
    INPUT_FILE = "Inference_aime_2024_Qwen3-8b.json"

print(f"Processing file: {INPUT_FILE}")

with open(INPUT_FILE, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Extract all boxed expressions from all content fields
all_boxed = []
for item in data:
    prompt = item.get("prompt", "")
    content = item.get("content", "")
    boxed_items = extract_boxed(content)
    if boxed_items:
        all_boxed.append({
            "prompt": prompt,
            "boxed_content": boxed_items[0]
        })
    else:
        all_boxed.append({
            "prompt": prompt,
            "boxed_content": None
        })

# Save the results to a new file
output_filename = f"boxed_{INPUT_FILE.split('/')[-1]}"
with open(output_filename, "w", encoding="utf-8") as f:
    json.dump(all_boxed, f, ensure_ascii=False, indent=2) 
print(f"File saved as: {output_filename}")