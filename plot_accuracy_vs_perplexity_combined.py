import json
import matplotlib.pyplot as plt
import os

# Prompt the user to enter the two directories
# (Alternatively, you can hardcode the paths below)
directory1 = "perplexity_based_results/run3/conditional_perplexity"
directory2 = "perplexity_based_results/random"

file_pattern = "full_evaluation_results_all_results_by_question_top{}.json"

oracle_accuracies_1 = []
total_accuracies_1 = []
x_labels_1 = []

oracle_accuracies_2 = []
total_accuracies_2 = []
x_labels_2 = []

for i in range(10, 0, -1):
    file_path1 = os.path.join(directory1, file_pattern.format(i))
    with open(file_path1, "r") as f1:
        data1 = json.load(f1)
        oracle_accuracies_1.append(data1["oracle_accuracy"])
        total_accuracies_1.append(data1["total_accuracy"])
        run_x1 = data1["total_number_of_predictions"] / 500
        x_labels_1.append(f"Top {int(run_x1)}")

    file_path2 = os.path.join(directory2, file_pattern.format(i))
    with open(file_path2, "r") as f2:
        data2 = json.load(f2)
        oracle_accuracies_2.append(data2["oracle_accuracy"])
        total_accuracies_2.append(data2["total_accuracy"])
        run_x2 = data2["total_number_of_predictions"] / 500
        x_labels_2.append(f"Top {int(run_x2)}")

plt.figure(figsize=(10, 6))
plt.plot(x_labels_1, oracle_accuracies_1, marker='x', label="Oracle Accuracy (Conditional Perplexity [run3])")
plt.plot(x_labels_1, total_accuracies_1, marker='x', linestyle='--', label="Total Accuracy (Conditional Perplexity [run3])")
plt.plot(x_labels_2, oracle_accuracies_2, marker='o', label="Oracle Accuracy (Standalone Perplexity [random])")
plt.plot(x_labels_2, total_accuracies_2, marker='o', linestyle='--', label="Total Accuracy (Standalone Perplexity [random])")
plt.xlabel("Run")
plt.ylabel("Accuracy")
plt.title("Perplexity vs. Accuracy (run3 & random)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("perplexity_vs_accuracy_combined.png")
plt.show() 