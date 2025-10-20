from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from datasets import load_dataset
import json
import argparse

MODEL_NAME = "Qwen/Qwen2.5-Math-7B"
DATASET_NAME = "HuggingFaceH4/MATH-500"

import os
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_MODEL_NAME = MODEL_NAME.split("/",1)[1]
SAFE_DATASET_NAME = DATASET_NAME.split("/",1)[1]
JOB_TYPE = "Inference"

ds = load_dataset(DATASET_NAME)
math500_ds = ds['test']
problems = math500_ds['problem']

PLAN_JSON_PATH = "planprompt1_Planning_453483_MATH-500_Qwen3-8B_iter1.json"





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

results = []

planprompt = "Solve the problem by utilizing the following plan."

combined_prompts = [
    f"{problem}\n{planprompt}\nPlan: {plan}\n"
    for problem, plan in zip(problems, plans)
]


# run inference
for prompt in combined_prompts:
    
    messages = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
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
            max_new_tokens=8192,
            temperature=1,
            num_return_sequences=1,
            do_sample=True,
        )

        # Slice off the prompt tokens, as in the qwen2 script
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]

        response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

        results.append({
            "prompt": prompt,
            "content": response,
        })
        print("prompt:", prompt)
        print("content:", response)

    # Clean up memory after each prompt
    del model_inputs, generated_ids
    import gc
    gc.collect()
    import torch
    torch.cuda.empty_cache()



filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}_QWENPROMPT1.json"
with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)