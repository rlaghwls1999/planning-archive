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
ANSWERS_JSON_PATH = "boxed/boxed_Inference_459393_MATH-500_planprompt1_gpt4omini.json"

# Load plans from JSON file
with open(PLAN_JSON_PATH, 'r', encoding='utf-8') as f:
    plan_data = json.load(f)

with open(ANSWERS_JSON_PATH, 'r', encoding='utf-8') as f:
    answer_data = json.load(f)

# Extract plans and problems from plan_data
plan_problems = [item['prompt'] for item in plan_data]
plans = [item['content'] for item in plan_data]

answers = [item['boxed_content'] for item in answer_data]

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

feelprompt = f"Return in just one number from a scale from 1-10, whether the plan to the problem intuitively feels correct."
combined_prompts = [
    f"{feelprompt}\nproblem: {problem}\nplan: {plan}\n"
    for problem, plan in zip(problems, plans)
]

# run inference
for combined_prompt in combined_prompts:
    messages = [
        {"role": "user", "content": combined_prompt}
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
            "prompt": combined_prompt,
            "content": response,
            "plan_file": PLAN_JSON_PATH
        })
        standalone_results.append({
            "prompt": combined_prompt,
            "content": response,
            "perplexity": standalone_perplexity,
            "plan_file": PLAN_JSON_PATH
        })
        conditional_results.append({
            "prompt": combined_prompt,
            "content": response,
            "perplexity": conditional_perplexity,
            "plan_file": PLAN_JSON_PATH
        })
        print("prompt:", combined_prompt)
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