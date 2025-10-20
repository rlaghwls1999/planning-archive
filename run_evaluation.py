from hojinkim.planning.extract_boxed import run_extract_boxed
from hojinkim.planning.check_score import run_check_score

input_file = "Inference_445701_MATH-500_Qwen3-8B.json"
answer_file = "boxed/boxed_answer_sheet"
boxed_output_file = f"boxed/boxed_{input_file}"
result_output_file = f"results/result_boxed_{input_file}"

# Step 1: Extract boxed answers
run_extract_boxed(input_file, boxed_output_file)

# Step 2: Score the results
run_check_score(boxed_output_file, answer_file, result_output_file)