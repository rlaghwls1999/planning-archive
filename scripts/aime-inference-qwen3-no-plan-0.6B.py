from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import json

MODEL_NAME = "Qwen/Qwen3-0.6b"
DATASET_NAME = "AIME"

import os
JOB_NUMBER = os.environ.get("SLURM_JOB_ID", "unknown")
SAFE_MODEL_NAME = MODEL_NAME.split("/",1)[1]
SAFE_DATASET_NAME = DATASET_NAME
JOB_TYPE = "Inference"

# Load AIME answer sheet
with open("aime_answersheet.json", "r", encoding="utf-8") as f:
    aime_data = json.load(f)

# Extract questions and correct answers
questions = [item["question"] for item in aime_data]
correct_answers = [item["correct_answer"] for item in aime_data]

print(f"Loaded {len(questions)} AIME problems")

# load the tokenizer and the model
print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    device_map="auto",
)
print("Model loaded successfully!")

results = []

boxprompt = "Please reason step by step, and put your final answer within \\boxed{}."
combined_prompts = [question + "\n" + boxprompt for question in questions]

print(f"Starting inference on {len(combined_prompts)} problems...")

# run inference
for i, prompt in enumerate(combined_prompts):
    print(f"\nProcessing problem {i+1}/{len(combined_prompts)}")
    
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
    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=4096,
            temperature=1,
            num_return_sequences=1,
            do_sample=True,
        )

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
            "question_id": aime_data[i]["id"],
            "year": aime_data[i]["year"],
            "question": questions[i],
            "correct_answer": correct_answers[i],
            "prompt": prompt,
            "content": content,
        })
        
        print(f"  Question ID: {aime_data[i]['id']} (Year: {aime_data[i]['year']})")
        print(f"  Correct Answer: {correct_answers[i]}")
        print(f"  Model Output: {content[:100]}..." if len(content) > 100 else f"  Model Output: {content}")

    # Clean up memory after each prompt
    del model_inputs, generated_ids
    import gc
    gc.collect()
    import torch
    torch.cuda.empty_cache()

print(f"\nInference completed! Saving results...")

filename = f"{JOB_TYPE}_{JOB_NUMBER}_{SAFE_DATASET_NAME}_{SAFE_MODEL_NAME}.json"
with open(filename, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

print(f"Results saved to: {filename}")
print(f"Total problems processed: {len(results)}") 