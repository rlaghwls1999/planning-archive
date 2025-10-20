#!/bin/bash
#SBATCH --partition=suma_rtx4090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/inference%j.out
#SBATCH --error=logs/inference%j.err

source /home/mjgwak/miniconda3/etc/profile.d/conda.sh
conda activate planning

export TRANSFORMERS_VERBOSITY=info
python run-math500-qwen2.5-perplexity-problemlogits2.py
