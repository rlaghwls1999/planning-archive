from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import LogitsProcessor
import torch
from datasets import load_dataset
import json
import gc

MODEL_NAME = "Qwen/Qwen3-8b"
DATASET_NAME = "HuggingFaceH4/MATH-500"

import os
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_MODEL_NAME = MODEL_NAME.split("/",1)[1]
SAFE_DATASET_NAME = DATASET_NAME.split("/",1)[1]
JOB_TYPE = "Inference"

ds = load_dataset(DATASET_NAME)
math500_ds = ds['test']
problems = math500_ds['problem']



class SuppressPromptNGrams(LogitsProcessor):
    def __init__(self, prompt_ids, n=3, tokenizer=None):
        self.n = n
        self.prompt_ngrams = set()
        self.tokenizer = tokenizer
        # Extract all n-grams from the prompt
        for i in range(len(prompt_ids) - n + 1):
            self.prompt_ngrams.add(tuple(prompt_ids[i:i+n]))

    def __call__(self, input_ids, scores):
        # Check last (n-1) tokens of current output
        if input_ids.shape[1] < self.n - 1:
            return scores
        prefix = tuple(input_ids[0, -(self.n-1):].tolist())

        # For each n-gram in the prompt that starts with this prefix
        for ng in self.prompt_ngrams:
            if ng[:-1] == prefix:
                # Ban the next token that would complete it
                banned_token = ng[-1]
                scores[:, banned_token] = -float("inf")
        return scores
    


# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
)

results = []

boxprompt = "Please reason step by step, and put your final answer within \\boxed{}."
combined_prompts = ["Q: " + problem + "\n" + boxprompt + "\nA: " for problem in problems]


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
    processor = SuppressPromptNGrams(model_inputs["input_ids"][0].tolist(), n=4)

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
            logits_processor=[processor]
        )

    for i in range(generated_ids.shape[0]):
        output_ids = generated_ids[i][len(model_inputs.input_ids[0]):].tolist() 

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0
            
        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        

        results.append({
            "prompt": prompt,
            "content": content,
        })
        print("prompt:", prompt)
        print("content:", content)

    # Clean up memory after each prompt
    del model_inputs, generated_ids
    gc.collect()
    torch.cuda.empty_cache()



filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}.json"
with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)