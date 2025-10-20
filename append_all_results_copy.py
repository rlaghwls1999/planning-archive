import json

# File paths
perplexity_file = "perplexity_files/newfeeltest/newfeeltest_perplexity_results_by_question.json"


base_inference_file = "boxed/boxed_inference_files/boxed_Inference_MATH500_noplan.json"

inference_files = [
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan1.json",
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan2.json",
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan3.json",
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan4.json",
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan5.json",
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan6.json",
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan7.json",
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan8.json",
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan9.json",
    "boxed/boxed_inference_files/boxed_inference_MATH500_plan10.json"

]
plan_files = [
    "plan_files/gpt-4o-mini-MATH500-plan1.json",
    "plan_files/gpt-4o-mini-MATH500-plan2.json",
    "plan_files/gpt-4o-mini-MATH500-plan3.json",
    "plan_files/gpt-4o-mini-MATH500-plan4.json",
    "plan_files/gpt-4o-mini-MATH500-plan5.json",
    "plan_files/gpt-4o-mini-MATH500-plan6.json",
    "plan_files/gpt-4o-mini-MATH500-plan7.json",
    "plan_files/gpt-4o-mini-MATH500-plan8.json",
    "plan_files/gpt-4o-mini-MATH500-plan9.json",
    "plan_files/gpt-4o-mini-MATH500-plan10.json"
]

# Load all data
with open(perplexity_file) as f:
    perplexity_data = json.load(f)
with open(base_inference_file) as f:
    base_inference_data = json.load(f)
plan_data = []
for pf in plan_files:
    with open(pf) as f:
        plan_data.append(json.load(f))
inference_data = []
for inf in inference_files:
    with open(inf) as f:
        inference_data.append(json.load(f))

results_by_question = {}

for i in range(len(base_inference_data)):
    qid = str(i+1)
    entry = {}
    entry["plans"] = []
    for plan_idx in range(len(plan_files)):
        plan_entry = {}
        # Plan text
        plan_entry[f"plan {plan_idx + 1}"] = plan_data[plan_idx][i]["content"]
        # Inference after plan
        plan_entry["inference_after_plan"] = inference_data[plan_idx][i]["boxed_content"]
        # Perplexity metrics
        # Find the perplexity entry for this plan (by plan_file)
        perplexity_list = perplexity_data[qid]
        plan_file_name = plan_files[plan_idx]
        # Find the perplexity dict for this plan
        perplexity_dict = next((p for p in perplexity_list if p["plan_file"] == plan_file_name), None)
        if perplexity_dict:
            plan_entry["standalone_perplexity"] = perplexity_dict["standalone_perplexity"]
            plan_entry["conditional_perplexity"] = perplexity_dict["conditional_perplexity"]
            plan_entry["plan_perplexity"] = perplexity_dict["plan_perplexity"]
        else:
            plan_entry["standalone_perplexity"] = None
            plan_entry["conditional_perplexity"] = None
            plan_entry["plan_perplexity"] = perplexity_dict["plan_perplexity"]
        entry["plans"].append(plan_entry)
    results_by_question[qid] = entry

# Save to file
with open("all_results_by_question.json", "w") as f:
    json.dump(results_by_question, f, indent=2)    