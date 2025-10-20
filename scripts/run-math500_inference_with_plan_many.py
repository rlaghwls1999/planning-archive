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



# Set the plan JSON path as a variable
PLAN_JSON_PATH = "planprompt1_Planning_453483_MATH-500_Qwen3-8B_iter1.json"




#testing with just 2 (remove later)
#math500_ds = math500_ds[:1]
#problems = [item['problem'] for item in math500_ds]
#math500_answers = [item['answer'] for item in math500_ds]



'''
gpqa_ds = load_dataset("hendrydong/gpqa_diamond")
gpqa_test = gpqa_ds['test']
gpqa_problems = [item['problem'] for item in gpqa_test]
'''

'''
import re
def extract_boxed(text):
    pattern = re.compile(r'\\boxed\{(?P<content>(?:[^{}]|\{(?P>content)\})*\}')
    match = pattern.search(text)
    if match:
        return match.group("content").strip()
    return ""

'''
'''
def extract_boxed(text):
    match = re.search(r"\\boxed\{(.+)\}", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return ""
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
# prepare the model input
# solutions prompt

planprompt = "Solve the problem by utilizing the following plan."
boxprompt = "Put your final answer within \\boxed{}."
combined_prompts = [
    f"{problem}\n{planprompt}\nPlan: {plan}\n{boxprompt}"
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


ITER = os.environ.get("ITER", "0")
filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}_iter{ITER}.json"
with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)