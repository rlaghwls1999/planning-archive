import sys
import json

file_paths = [
"gpt-4o-mini-MATH500-newplan1.json",
"gpt-4o-mini-MATH500-newplan2.json",
"gpt-4o-mini-MATH500-newplan3.json",
"gpt-4o-mini-MATH500-newplan4.json",
"gpt-4o-mini-MATH500-newplan5.json",
"gpt-4o-mini-MATH500-newplan6.json",
"gpt-4o-mini-MATH500-newplan7.json",
"gpt-4o-mini-MATH500-newplan8.json",
"gpt-4o-mini-MATH500-newplan9.json",
"gpt-4o-mini-MATH500-newplan10.json"
]


replacement_strings = ["Write anything about the problem."]*10

for file_path, replacement in zip(file_paths, replacement_strings):
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    # Replace 'content' field in each object
    for obj in data:
        if 'content' in obj:
            obj['content'] = replacement
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Updated {file_path} with content: {replacement}") 