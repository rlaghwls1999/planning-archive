import json
import matplotlib.pyplot as plt
import numpy as np

SAMPLE_START = 8
SAMPLE_END = 10

# Load data
'''
with open('run3/run3_perplexity_results_by_question.json') as f:
    run3 = json.load(f)

'''

with open('run3/run3_perplexity_results_by_question.json') as f:
    run4 = json.load(f)


problems = sorted(run4.keys(), key=lambda x: int(x))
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

conditional = []
standalone = []
for problem in problems:
    conditional.extend([entry['conditional_perplexity'] for entry in run4[problem]])
    standalone.extend([entry['standalone_perplexity'] for entry in run4[problem]])

# Plot
plt.figure(figsize=(24,6))
plt.plot(x, conditional, label='conditional perplexity', color='blue', marker='o', markersize=3, linewidth=1)
plt.plot(x, standalone, label='standalone perplexity', color='red', marker='o', markersize=3, linewidth=1)

# Set x-ticks at the center of each problem group
problem_centers = [i * (iterations + 1) + iterations // 2 for i in range(num_problems)]
plt.xticks(problem_centers, problems, rotation=90)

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
plt.ylabel('Conditional Perplexity')
plt.title(f"Conditional/Standalone Perplexity by Problem and Iteration (Problems: {SAMPLE_START}~{SAMPLE_END} )")
plt.legend()
plt.tight_layout()
plt.grid(True, axis='y', linestyle='--', alpha=0.5)
plt.ylim(1, 1.4)
plt.savefig('perplexity_all_problems-easier.png', dpi=300)
plt.show()