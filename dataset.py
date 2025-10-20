from datasets import load_dataset
import random
import json
#from transformers import AutoModelForCausalLM, AutoTokenizer
#import torch

'''



math500_ds = load_dataset("EleutherAI/hendrycks_math", "algebra")
math500_test = math500_ds['test']
math500_problems = [item['problem'] for item in math500_test]
math500_solutions = [item['solution'] for item in math500_test]


for i in range(10):
    print(f"====solution {i}: {math500_solutions[i]}====\n")
'''
'''

num_samples=1

ds = load_dataset("HuggingFaceH4/MATH-500")
math500_ds = ds['test']
math500_ds_split = math500_ds[:num_samples]
math500_problems = [item['problem'] for item in math500_ds]
math500_answers = [item['answer'] for item in math500_ds]

model_name = "Qwen/Qwen3-8B"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto",
)

# prepare the model input
boxprompt = "Please reason step by step, and put your final answer within \boxed{}."
problems = math500_ds_split['problem']
combined_prompts = [problem + "\n" + boxprompt for problem in problems]
prompt = math500_ds_split['problem']

messages = [
    {"role": "user", "content": prompt + boxprompt}
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=True # Switches between thinking and non-thinking modes. Default is True.
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# conduct text completion
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=2048
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

# parsing thinking content
try:
    # rindex finding 151668 (</think>)
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

print("thinking content:", thinking_content)
print("content:", content)
'''
'''

from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from datasets import load_dataset
import json
import random
random.seed(42)

DATASET_NAME = "Idavidrein/gpqa"
CONFIG_NAME = 'gpqa_diamond'
PLAN_JSON_PATH = "Planning_457017_gpqa_planprompt1_gpt4omini.json"


# Load plans from JSON file
with open(PLAN_JSON_PATH, 'r', encoding='utf-8') as f:
    plan_data = json.load(f)

# Extract plans and problems from plan_data
plan_problems = [item['prompt'] for item in plan_data]
plans = [item['content'] for item in plan_data]



ds = load_dataset(DATASET_NAME, CONFIG_NAME)
gpqa_ds = ds['train']
gpqa_questions = gpqa_ds['Question']
gpqa_choice1 = gpqa_ds['Correct Answer']
gpqa_choice2 = gpqa_ds['Incorrect Answer 1']
gpqa_choice3 = gpqa_ds['Incorrect Answer 2']
gpqa_choice4 = gpqa_ds['Incorrect Answer 3']

all_choices = []

for q,c1,c2,c3,c4 in zip(gpqa_questions,gpqa_choice1,gpqa_choice2,gpqa_choice3,gpqa_choice4):
    choices_entry = {
        "question": q,
        "choices": [
            ("choice 1", c1),
            ("choice 2", c2),
            ("choice 3", c3),
            ("choice 4", c4),
        ]
    }
    all_choices.append(choices_entry)


answer_sheet = []
fullprompts = []
for entry, plan in zip(all_choices, plans):
    question = entry['question']
    choices = entry["choices"]
    correct_answer = choices[0][1]
    
    boxprompt = "Choose the single, most likely answer choice, and put your final answer within \\boxed{}."
    planprompt = "Solve the problem by utilizing the following plan."

    random.shuffle(choices)
    fullprompt = f"{question}\n{planprompt}\n{boxprompt}\n"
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


for prompt in fullprompts:
    print(prompt)
    '''

#define perplexity files list
plan_perplexity_files = [
"perplexity_files/Conditional-perplexity_462639_MATH-500_Qwen2.5-Math-7B.json",
"perplexity_files/Conditional-perplexity_462640_MATH-500_Qwen2.5-Math-7B.json",
"perplexity_files/Conditional-perplexity_462641_MATH-500_Qwen2.5-Math-7B.json",
"perplexity_files/Conditional-perplexity_462642_MATH-500_Qwen2.5-Math-7B.json",
"perplexity_files/Conditional-perplexity_462643_MATH-500_Qwen2.5-Math-7B.json",
"perplexity_files/Conditional-perplexity_462644_MATH-500_Qwen2.5-Math-7B.json",
"perplexity_files/Conditional-perplexity_462645_MATH-500_Qwen2.5-Math-7B.json",
"perplexity_files/Conditional-perplexity_462646_MATH-500_Qwen2.5-Math-7B.json",
"perplexity_files/Conditional-perplexity_462647_MATH-500_Qwen2.5-Math-7B.json",
"perplexity_files/Conditional-perplexity_462648_MATH-500_Qwen2.5-Math-7B.json",

]

all_plan_perplexities = []
#load perplexity files
for i, file in enumerate(plan_perplexity_files):
    with open(file, 'r', encoding='utf-8') as f:
        plan_perplexity_data = json.load(f) 
        all_plan_perplexities.append([entry['plan_perplexity'] for entry in plan_perplexity_data['perplexities']])

print(len(all_plan_perplexities))
print(all_plan_perplexities[0][1])
