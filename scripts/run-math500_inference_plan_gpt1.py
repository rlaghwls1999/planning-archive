import os
from datasets import load_dataset
import json
from openai import OpenAI
import time

# Configuration
DATASET_NAME = "HuggingFaceH4/MATH-500"
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_DATASET_NAME = DATASET_NAME.split("/", 1)[1]
JOB_TYPE = "Inference"
GPT_MODEL = "gpt-4o-mini"


API_KEY = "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"
client = OpenAI(api_key=API_KEY)

# Load dataset
ds = load_dataset(DATASET_NAME)
math500_ds = ds['test']
problems = math500_ds['problem']

PLAN_JSON_PATH = "plan_files/gpt-4o-mini-MATH500-plan1.json"


# Load plans from JSON file
with open(PLAN_JSON_PATH, 'r', encoding='utf-8') as f:
    plan_data = json.load(f)

# Extract plans and problems from plan_data
plan_problems = [item['prompt'] for item in plan_data]
plans = [item['content'] for item in plan_data]

# Check alignment
if len(problems) != len(plans):
    raise ValueError(f"Number of problems in dataset ({len(problems)}) does not match number of plans ({len(plans)})")

results = []

planprompt = "Solve the problem by utilizing the following plan."
boxprompt = "Put your final answer within \\boxed{}."

combined_prompts = [
    f"{problem}\n{planprompt}\nPlan: {plan}\n{boxprompt}"
    for problem, plan in zip(problems, plans)
]


results = []

for prompt in combined_prompts:
    
    response = client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=4096,
        temperature=0,
    )
    
    content = response.choices[0].message.content
    
    results.append({
        "prompt": prompt,
        "content": content,
        "model": GPT_MODEL,
        "plan_file": PLAN_JSON_PATH
    })
        
# Save results
filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_planprompt1_gpt4omini.json"


with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
