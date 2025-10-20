import json
import csv
from dataset import load_dataset

# File paths
json_path= 'gpqa_answersheet.json'

DATASET_NAME = "Idavidrein/gpqa"
CONFIG_NAME = 'gpqa_diamond'
ds = load_dataset(DATASET_NAME, CONFIG_NAME)
gpqa_ds = ds['train'][:3]
gpqa_questions = gpqa_ds['Question']

# Read questions from CSV
questions = []
for question in gpqa_questions: 
    questions.append(question)
    print(question)

# Read JSON
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# Sanity check
if len(data) != len(questions):
    raise ValueError(f"Length mismatch: {len(data)} JSON entries vs {len(questions)} questions in CSV")

# Append question to each entry
for entry, question in zip(data, questions):
    entry['question'] = question

# Overwrite the original JSON file
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"Appended 'question' to each entry in {json_path}.") 