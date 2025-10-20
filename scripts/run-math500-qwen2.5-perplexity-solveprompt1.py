from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from datasets import load_dataset
import json
import argparse
import torch.nn.functional as F

MODEL_NAME = "Qwen/Qwen2.5-Math-7B"
DATASET_NAME = "HuggingFaceH4/MATH-500"

import os
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_MODEL_NAME = MODEL_NAME.split("/",1)[1]
SAFE_DATASET_NAME = DATASET_NAME.split("/",1)[1]
JOB_TYPE = "Inference-perplexity"
PROMPT_NUMBER = "1"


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

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
)

def compute_perplexity_standalone(model, tokenizer, text):
    encodings = tokenizer(text, return_tensors="pt")
    input_ids = encodings.input_ids.to(model.device)
    with torch.no_grad():
        outputs = model(input_ids, labels=input_ids)
        loss = outputs.loss
    return torch.exp(loss).item()

def compute_perplexity_conditional(model, tokenizer, prompt, response):
    # Concatenate prompt and response
    full_text = prompt + response
    encodings = tokenizer(full_text, return_tensors="pt")
    input_ids = encodings.input_ids.to(model.device)
    # Find the index where the response starts
    prompt_enc = tokenizer(prompt, return_tensors="pt")
    prompt_len = prompt_enc.input_ids.shape[1]
    # Create labels: -100 for prompt tokens, actual ids for response tokens
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100
    with torch.no_grad():
        outputs = model(input_ids, labels=labels)
        loss = outputs.loss
    return torch.exp(loss).item()

results = []
standalone_results = []
conditional_results = []

planboxprompt = "Solve the following math problem efficiently and clearly:\n\n- For simple problems (2 steps or fewer):\nProvide a concise solution with minimal explanation.\n\n- For complex problems (3 steps or more):\nUse this step-by-step format:\n\n## Step 1: [Concise description]\n[Brief explanation and calculations]\n\n## Step 2: [Concise description]\n[Brief explanation and calculations]\n\n...\n\nRegardless of the approach, always conclude with:\n\nTherefore, the final answer is: $\\boxed{answer}$. I hope it is correct.\n\nWhere [answer] is just the final number or expression that solves the problem."

combined_prompts = [
    f"{problem}\n{plan}\n{planboxprompt}"
    for problem, plan in zip(problems, plans)
]

# run inference
for prompt in combined_prompts:
    messages = [
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=4096,
            temperature=0,
            num_return_sequences=1,
        )

        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        # Standalone perplexity
        standalone_perplexity = compute_perplexity_standalone(model, tokenizer, response)
        # Conditional perplexity (prompt + response, only response tokens counted)
        conditional_perplexity = compute_perplexity_conditional(model, tokenizer, text, response)

        results.append({
            "prompt": prompt,
            "content": response,
            "plan_file": PLAN_JSON_PATH
        })
        standalone_results.append({
            "prompt": prompt,
            "content": response,
            "perplexity": standalone_perplexity,
            "plan_file": PLAN_JSON_PATH
        })
        conditional_results.append({
            "prompt": prompt,
            "content": response,
            "perplexity": conditional_perplexity,
            "plan_file": PLAN_JSON_PATH
        })
        print("prompt:", prompt)
        print("content:", response)
        print("standalone perplexity:", standalone_perplexity)
        print("conditional perplexity:", conditional_perplexity)

    # Clean up memory after each prompt
    del model_inputs, generated_ids
    import gc
    gc.collect()
    import torch
    torch.cuda.empty_cache()

filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}_GPTPROMPT{PROMPT_NUMBER}.json"
with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# Save results to two files
filename_standalone = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}_GPTPROMPT{PROMPT_NUMBER}_standalone_perplexity.json"
filename_conditional = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}_GPTPROMPT{PROMPT_NUMBER}_conditional_perplexity.json"
with open(filename_standalone, "w", encoding="utf-8") as f:
    json.dump(standalone_results, f, ensure_ascii=False, indent=2)
with open(filename_conditional, "w", encoding="utf-8") as f:
    json.dump(conditional_results, f, ensure_ascii=False, indent=2) 