#!/bin/bash
#SBATCH --partition=dell_rtx3090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=50:00:00
#SBATCH --output=logs/probability-calculator%j.out
#SBATCH --error=logs/probability-calculator%j.err
#SBATCH --array=0-499

source /home/hojinkim/miniconda3/etc/profile.d/conda.sh
conda activate planning


export TRANSFORMERS_VERBOSITY=info
export CUDA_VISIBLE_DEVICES=0

BATCH_SIZE=1
TOTAL_EXAMPLES=500
BATCH_NUM=${SLURM_ARRAY_TASK_ID:-0}

START_IDX=$((BATCH_NUM * BATCH_SIZE))
END_IDX=$((START_IDX + BATCH_SIZE))

if [ $END_IDX -gt $TOTAL_EXAMPLES ]; then
    END_IDX=$TOTAL_EXAMPLES
fi

# Create outputs directory if it doesn't exist
mkdir -p confidence-test

python confidence_list.py \
    --input_file ../benchmarks/math/inference-files/math-Qwen3-8B-all.json \
    --batch_size 1 \
    --model_name Qwen/Qwen3-8b \
    --input_field_name "model_input" \
    --output_field_name "output" \
    --start_idx $START_IDX \
    --end_idx $END_IDX \
    --force \
    --output_file "confidence-test/all_batch_${START_IDX}_${END_IDX}_confidence_list_${SLURM_JOB_ID}.json"