import os
from datasets import load_dataset
import json
from openai import OpenAI
import time

# Configuration
DATASET_NAME = "Idavidrein/gpqa"
CONFIG_NAME = 'gpqa_diamond'
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_DATASET_NAME = DATASET_NAME.split("/", 1)[1]
JOB_TYPE = "Planning"
GPT_MODEL = "gpt-4o-mini"

ds = load_dataset(DATASET_NAME, CONFIG_NAME)
gpqa_ds = ds['train']
gpqa_questions = gpqa_ds['Question']


API_KEY = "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"
client = OpenAI(api_key=API_KEY)

# Load dataset

# Planning prompts
planprompt1 = "You are a skilled math coach.\nExplain how to solve the following math problem.\nFocus on strategy and key ideas.\nRespond in just one or two sentences. Return only the guidelines as plain text."
planprompt2 = "You are an expert in prompt engineering for large language models (LLMs). Your task is to create a highly effective, step-by-step prompt that will enable another LLM to solve mathematical problems accurately and reliably. The generated prompt should ensure the LLM:\n1. Understands the problem deeply by parsing components (variables, operations, goals).\n2. Breaks down solutions systematically with clear reasoning, intermediate steps, and verification.\n3. Adapts to problem types (algebra, calculus, word problems, etc.) with context-aware strategies.\n4. Avoids common pitfalls (e.g., arithmetic errors, misapplied rules) by self-checking logic.\n5. Provides answers in a structured format (e.g., “Final Answer: [boxed result]”).\nReturn only the guidelines as plain text."
planprompt3 = "Create a clear and effective prompt that will help another LLM solve math problems accurately. The prompt should instruct the LLM to:\n1. Understand the problem (identify key parts like variables, operations, and goals).\n2. Solve step-by-step with logical reasoning and show all work.\n3. Check for errors before finalizing the answer.\n4. Format the answer neatly (e.g., “Final Answer: [boxed result]”).\nReturn only the guidelines as plain text."
planprompthighlevel = "Create an abstract, high-level plan that can be used to solve the following math problem.\nRespond in just one or two sentences.\nReturn only the guidelines as plain text."
planpromptlowlevel = "Create an extremely detailed, step-by-step plan that can be used to solve the following math problem.\nRespond in just one or two sentences.\nReturn only the guidelines as plain text."

combined_prompts = [question + "\n" + planprompt1 for question in gpqa_questions]

results = []

for prompt in combined_prompts:
    
    response = client.chat.completions.create(
        model=GPT_MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=4096,
        temperature=1,
    )
    
    content = response.choices[0].message.content
    
    results.append({
        "prompt": prompt,
        "content": content,
        "model": GPT_MODEL,
    })
        
# Save results
filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_planprompt1_gpt4omini.json"


with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
