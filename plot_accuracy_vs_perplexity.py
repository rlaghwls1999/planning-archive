import json
import matplotlib.pyplot as plt
import os

# Directory containing your files
directory = ""
# File pattern
file_pattern = "full_evaluation_results_all_results_by_question_top{}.json"

oracle_accuracies = []
total_accuracies = []
x_labels = []

for i in range(10, 0, -1):
    file_path = os.path.join(directory, file_pattern.format(i))
    with open(file_path, "r") as f:
        data = json.load(f)
        oracle_accuracies.append(data["oracle_accuracy"])
        total_accuracies.append(data["total_accuracy"])
        run_x = data["total_number_of_predictions"] / 500
        x_labels.append(f"Top {int(run_x)}")

plt.figure(figsize=(10, 6))
plt.plot(x_labels, oracle_accuracies, marker='o', label="Oracle Accuracy")
plt.plot(x_labels, total_accuracies, marker='s', label="Total Accuracy")
plt.xlabel("Run")
plt.ylabel("Accuracy")
plt.title("Random Perplexity vs. Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("randomvsaccuracy.png")
plt.show()