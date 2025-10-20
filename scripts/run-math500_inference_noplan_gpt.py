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
PLAN_FILE = "None"


API_KEY = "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"
client = OpenAI(api_key=API_KEY)

# Load dataset
ds = load_dataset(DATASET_NAME)
math500_ds = ds['test']
problems = math500_ds['problem']


boxprompt = "Put your final answer within \\boxed{}."
combined_prompts = [problem + boxprompt for problem in problems]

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
        "plan_file": "None"
    })
        
# Save results
filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_planprompt1_gpt4omini.json"


with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
