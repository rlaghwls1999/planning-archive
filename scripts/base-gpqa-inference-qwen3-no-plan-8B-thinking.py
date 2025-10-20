from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json

MODEL_NAME = "Qwen/Qwen3-8b"
DATASET_NAME = "GPQA"

import os
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_MODEL_NAME = MODEL_NAME.split("/",1)[1]
SAFE_DATASET_NAME = DATASET_NAME
JOB_TYPE = "Inference"

# Load GPQA answer sheet
with open("answers_gpqa.json", "r", encoding="utf-8") as f:
    gpqa_data = json.load(f)

# Extract questions and correct answers
questions = [item["question"] for item in gpqa_data]
correct_answers = [item["correct_choice_value"] for item in gpqa_data]

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
)

results = []

boxprompt = "Please reason step by step, and put your final answer within \\boxed{}."
combined_prompts = [question + "\n" + boxprompt for question in questions]

# run inference
for i, prompt in enumerate(combined_prompts):
    
    messages = [
        {"role": "user", "content": f"{prompt}"}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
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

    for j in range(generated_ids.shape[0]):
        output_ids = generated_ids[j][len(model_inputs.input_ids[0]):].tolist() 

        # parsing thinking content
        try:
            # rindex finding 151668 (</think>)
            index = len(output_ids) - output_ids[::-1].index(151668)
        except ValueError:
            index = 0

        thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
        content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")
        

        results.append({
            "question_idx": i,
            "question": questions[i],
            "correct_answer": correct_answers[i],
            "prompt": prompt,
            "content": content,
        })
        print(f"Question {i+1}/{len(questions)}:")
        print("Question:", questions[i][:100] + "..." if len(questions[i]) > 100 else questions[i])
        print("Correct Answer:", correct_answers[i])
        print("Model Output:", content[:200] + "..." if len(content) > 200 else content)
        print("-" * 80)

    # Clean up memory after each prompt
    del model_inputs, generated_ids
    import gc
    gc.collect()
    import torch
    torch.cuda.empty_cache()

filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}.json"
with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2) 