import json
import matplotlib.pyplot as plt
import numpy as np

SAMPLE_START = 0
SAMPLE_END = 20

runA_name = "run3"
runB_name = "run4"
PERPLEXITY_TYPE = "conditional"
#PERPLEXITY_TYPE = "standalone"

# Load data
with open(f"{runA_name}/{runA_name}_perplexity_results_by_question.json") as f:
    runA = json.load(f)
with open(f"{runB_name}/{runB_name}_perplexity_results_by_question.json") as f:
    runB = json.load(f)


problems = sorted(runA.keys(), key=lambda x: int(x))
problems = problems[SAMPLE_START:SAMPLE_END]
num_problems = len(problems)
iterations = 10

# Prepare x-axis: for each problem, 10 iterations
x = []
labels = []
for i, problem in enumerate(problems):
    for j in range(iterations):
        x.append(i * (iterations + 1) + j)  # +1 for spacing between problems
        labels.append(problem if j == iterations // 2 else "")

runA_y = []
runB_y = []
for problem in problems:
    runA_y.extend([entry[f"{PERPLEXITY_TYPE}_perplexity"] for entry in runA[problem]])
    runB_y.extend([entry[f"{PERPLEXITY_TYPE}_perplexity"] for entry in runB[problem]])

# Plot
plt.figure(figsize=(24,6))
plt.plot(x, runA_y, label=f"{runA_name}", color='blue', marker='o', markersize=3, linewidth=1)
plt.plot(x, runB_y, label=f"{runB_name}", color='red', marker='o', markersize=3, linewidth=1)

# Set x-ticks at the center of each problem group
problem_centers = [i * (iterations + 1) + iterations // 2 for i in range(num_problems)]


import matplotlib.ticker as ticker

N=1
# Major ticks: problem centers (already set)
plt.xticks(
    [c for i, c in enumerate(problem_centers) if i % N == 0],
    [problems[i] for i in range(len(problems)) if i % N == 0],
    rotation=90,
    fontsize=14,
    fontweight='bold',
    color='darkblue',
)
# Minor ticks: every iteration within each problem
minor_ticks = []
minor_labels = []
for i in range(num_problems):
    for j in range(iterations):
        minor_ticks.append(i * (iterations + 1) + j)
        # Optionally, label only the first problem's iterations for clarity
        #if i == 0:
        minor_labels.append(str(j+1))
        #else:minor_labels.append("")

plt.grid(True, which='minor', axis='x', linestyle=':', color='gray', alpha=0.5)
# (Optional) Make major gridlines for problems more visible
plt.grid(True, which='major', axis='x', linestyle='-', color='black', alpha=0.7)
plt.gca().set_xticks(minor_ticks, minor=True)
# Optionally, label minor ticks for the first problem only:
plt.gca().set_xticklabels(minor_labels, minor=True, rotation=90, fontsize=7)
# Make minor ticks visible
plt.tick_params(axis='x', which='minor', length=4, color='gray')

plt.xlabel('Problem Number')
plt.ylabel(f"{PERPLEXITY_TYPE} Perplexity")
plt.title(f"{PERPLEXITY_TYPE} Perplexity by Problem and Iteration ({SAMPLE_START}~{SAMPLE_END})")
plt.legend()
plt.tight_layout()
plt.grid(True, axis='y', linestyle='--', alpha=0.5)
plt.savefig(f"{runA_name}vs{runB_name}_{PERPLEXITY_TYPE}_perplexity_({SAMPLE_START}~{SAMPLE_END}).png", dpi=300)
plt.show()