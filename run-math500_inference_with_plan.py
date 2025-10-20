from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from datasets import load_dataset
import json
import argparse

MODEL_NAME = "Qwen/Qwen3-8B"
DATASET_NAME = "HuggingFaceH4/MATH-500"

import os
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_MODEL_NAME = MODEL_NAME.split("/",1)[1]
SAFE_DATASET_NAME = DATASET_NAME.split("/",1)[1]
JOB_TYPE = "Inference"

ds = load_dataset(DATASET_NAME)
math500_ds = ds['test']
problems = math500_ds['problem']

PLAN_JSON_PATH = "Planning_455358_MATH-500_planprompt1_gpt4omini.json"

# Set the plan JSON path as a variable
'''
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_454951_MATH-500_Qwen3-8B_iter1.json"
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_454952_MATH-500_Qwen3-8B_iter2.json"
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_454953_MATH-500_Qwen3-8B_iter3.json"
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_454954_MATH-500_Qwen3-8B_iter4.json"
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_454955_MATH-500_Qwen3-8B_iter5.json"
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_454956_MATH-500_Qwen3-8B_iter6.json"
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_454957_MATH-500_Qwen3-8B_iter7.json"
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_455152_MATH-500_Qwen3-8B_iter3.json"
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_455153_MATH-500_Qwen3-8B_iter1.json"
PLAN_JSON_PATH = "planning_files/planprompthighlevel_Planning_455153_MATH-500_Qwen3-8B_iter1.json"


PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_454958_MATH-500_Qwen3-8B_iter10.json"
PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_454983_MATH-500_Qwen3-8B_iter10.json"
PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_454984_MATH-500_Qwen3-8B_iter8.json"
PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_454985_MATH-500_Qwen3-8B_iter9.json"
PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_454986_MATH-500_Qwen3-8B_iter1.json"
PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_454987_MATH-500_Qwen3-8B_iter2.json"
PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_454988_MATH-500_Qwen3-8B_iter3.json"
PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_454989_MATH-500_Qwen3-8B_iter4.json"
PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_455002_MATH-500_Qwen3-8B_iter5.json"
PLAN_JSON_PATH = "planning_files/planpromptlowlevel_Planning_455003_MATH-500_Qwen3-8B_iter6.json"
'''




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
boxprompt = "Put your final answer within \\boxed{}."
combined_prompts = [
    f"{problem}\n{planprompt}\nPlan: {plan}\n{boxprompt}"
    for problem, plan in zip(problems, plans)
]


# run inference
for prompt in combined_prompts:
    
    messages = [
        {"role": "user", "content": f"{prompt} /no_think"}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    # conduct text completion
    
    # sampling n=10
    with torch.no_grad():
        '''
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=8192,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            min_p=0,
            num_return_sequences=1,
            do_sample=True,
        )
    
        '''
        
    # sampling n=1
    
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=8192,
            temperature=1,
            num_return_sequences=1,
            do_sample=True,
        )
        #'''

    for i in range(generated_ids.shape[0]):
        output_ids = generated_ids[i][len(model_inputs.input_ids[0]):].tolist() 

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        
        # Only save the prompt and final content, not the full outputs or thinking content
        ###testing with saving content
        #boxed_result = extract_boxed(content)

        results.append({
            "prompt": prompt,
            "content": content,
        })
        print("prompt:", prompt)
        print("content:", content)

    # Clean up memory after each prompt
    del model_inputs, generated_ids
    import gc
    gc.collect()
    import torch
    torch.cuda.empty_cache()



filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}.json"
with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)