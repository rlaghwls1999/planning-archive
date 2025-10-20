#!/bin/bash
#SBATCH --partition=suma_rtx4090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=50:00:00
#SBATCH --output=logs/probability-calculator%j.out
#SBATCH --error=logs/probability-calculator%j.err


source /home/hojinkim/miniconda3/etc/profile.d/conda.sh
conda activate planning


export TRANSFORMERS_VERBOSITY=info
export CUDA_VISIBLE_DEVICES=0

python confidence_list_optimized_unconditional.py \
    --input_file ../benchmarks/math/inference-files/math-Qwen3-8B-all-processed.json \
    --output_file processed-math500-confidence-list-unconditional.json \
    --model_name Qwen/Qwen3-8b \
