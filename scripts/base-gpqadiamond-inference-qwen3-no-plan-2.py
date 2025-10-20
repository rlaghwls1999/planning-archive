from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from datasets import load_dataset
import json
import random
random.seed(42)



MODEL_NAME = "Qwen/Qwen3-0.6B"
DATASET_NAME = "Idavidrein/gpqa"
CONFIG_NAME = 'gpqa_diamond'

import os
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_MODEL_NAME = MODEL_NAME.split("/",1)[1]
SAFE_DATASET_NAME = DATASET_NAME.split("/",1)[1]
JOB_TYPE = "Inference"


ds = load_dataset(DATASET_NAME, CONFIG_NAME)
gpqa_ds = ds['train']
gpqa_ds_split = gpqa_ds
gpqa_questions = gpqa_ds_split['Question']
gpqa_choice1 = gpqa_ds_split['Correct Answer']
gpqa_choice2 = gpqa_ds_split['Incorrect Answer 1']
gpqa_choice3 = gpqa_ds_split['Incorrect Answer 2']
gpqa_choice4 = gpqa_ds_split['Incorrect Answer 3']

all_questions = []

for q,c1,c2,c3,c4 in zip(gpqa_questions,gpqa_choice1,gpqa_choice2,gpqa_choice3,gpqa_choice4):
    question_entry = {
        "question": q,
        "choices": [
            ("choice 1", c1),
            ("choice 2", c2),
            ("choice 3", c3),
            ("choice 4", c4),
        ]
    }
    all_questions.append(question_entry)


answer_sheet = []
fullprompts = []
for entry in all_questions:
    choices = entry["choices"]
    question = entry["question"]
    correct_answer = choices[0][1]

    random.shuffle(choices)
    fullprompt = question
    for idx, (label, value) in enumerate(choices, 1):
        fullprompt += f"\nchoice {idx}: {value.strip()}"
        if value == correct_answer: 
            correct_choice_idx = idx
            correct_value = value

    fullprompts.append(fullprompt)
    answer_sheet.append({
        "correct_choice_idx": correct_choice_idx,
        "correct_choice_value": correct_value,
        })

boxprompt = "Choose the single, most likely answer choice, and put your final answer within \\boxed{}."
combined_prompts = [prompt + "\n" + boxprompt for prompt in fullprompts]


# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
)

results = []
# run inference
for prompt in combined_prompts:
    
    messages = [
        {"role": "user", "content": f"{prompt}"}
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
        #'''
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=4096,
            temperature=1,
            num_return_sequences=1,
            do_sample=True,
        )
    
        '''
    # sampling n=1
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=4096,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            min_p=0,
            num_return_sequences=1,
            do_sample=True,
        )
        '''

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
    
answer_filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}_answer.json"
with open(answer_filename, "w", encoding="utf-8") as f:
    json.dump(answer_sheet, f, ensure_ascii=False, indent=2)