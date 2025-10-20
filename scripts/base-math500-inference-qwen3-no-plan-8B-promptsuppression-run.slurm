#!/bin/bash
#SBATCH --partition=suma_rtx4090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/inference%j.out
#SBATCH --error=logs/inference%j.err

source /home/hojinkim/miniconda3/etc/profile.d/conda.sh
conda activate planning

python base-math500-inference-qwen3-no-plan-8B-promptsuppression.py