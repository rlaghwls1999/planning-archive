from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from datasets import load_dataset
import json

MODEL_NAME = "Qwen/Qwen3-8B"
DATASET_NAME = "HuggingFaceH4/MATH-500"


import os
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_MODEL_NAME = MODEL_NAME.split("/",1)[1]
SAFE_DATASET_NAME = DATASET_NAME.split("/",1)[1]
JOB_TYPE = "Planning"


ds = load_dataset(DATASET_NAME)
math500_ds = ds['test']
problems = math500_ds['problem']

#testing with just 2 (remove later)
#problems = [item['problem'] for item in math500_ds]
#math500_answers = [item['answer'] for item in math500_ds]
'''
gpqa_ds = load_dataset("hendrydong/gpqa_diamond")
gpqa_test = gpqa_ds['test']
gpqa_problems = [item['problem'] for item in gpqa_test]
'''



# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype="auto",
    device_map="auto",
)



results = []
# prepare the model input
# solutions prompt

# planning prompt
planprompt1 = "You are a skilled math coach.\nExplain how to solve the following math problem.\nFocus on strategy and key ideas.\nRespond in just one or two sentences. Return only the guidelines as plain text."
planprompt2 = "You are an expert in prompt engineering for large language models (LLMs). Your task is to create a highly effective, step-by-step prompt that will enable another LLM to solve mathematical problems accurately and reliably. The generated prompt should ensure the LLM:\n1. Understands the problem deeply by parsing components (variables, operations, goals).\n2. Breaks down solutions systematically with clear reasoning, intermediate steps, and verification.\n3. Adapts to problem types (algebra, calculus, word problems, etc.) with context-aware strategies.\n4. Avoids common pitfalls (e.g., arithmetic errors, misapplied rules) by self-checking logic.\n5. Provides answers in a structured format (e.g., “Final Answer: [boxed result]”).\nReturn only the guidelines as plain text."
planprompt3 = "Create a clear and effective prompt that will help another LLM solve math problems accurately. The prompt should instruct the LLM to:\n1. Understand the problem (identify key parts like variables, operations, and goals).\n2. Solve step-by-step with logical reasoning and show all work.\n3. Check for errors before finalizing the answer.\n4. Format the answer neatly (e.g., “Final Answer: [boxed result]”).\nReturn only the guidelines as plain text."
planprompthighlevel = "Create an abstract, high-level plan that can be used to solve the following math problem.\nRespond in just one or two sentences.\nReturn only the guidelines as plain text."
planpromptlowlevel = "Create an extremely detailed, step-by-step plan that can be used to solve the following math problem.\nRespond in just one or two sentences.\nReturn only the guidelines as plain text."

combined_prompts = [problem + "\n" + planprompthighlevel for problem in problems]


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
            max_new_tokens=4096,
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            min_p=0,
            num_return_sequences=1,
            do_sample=True,
        )
        '''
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


        results.append({
            "prompt": prompt,
            "content": content,
        })
        
        print("prompt:", prompt)
        print("content:", content)

    del model_inputs, generated_ids
    import gc
    gc.collect()
    import torch
    torch.cuda.empty_cache()


ITER = os.environ.get("ITER", "0")
filename = f"planprompthighlevel_{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}_iter{ITER}.json"
with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)