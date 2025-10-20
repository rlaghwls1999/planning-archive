#!/bin/bash
#SBATCH --partition=suma_rtx4090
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

python calculate-all-metrics-mine-conditional-masking.py \
    --filepath ../benchmarks/math/inference-files/math-Qwen3-8B-all-boxed-only.json\
    --model_dir Qwen/Qwen3-8b\
    --input_field "model_input"\
    --output_field "output"\
    --max_seq_length 2048 \
    --start_index $START_IDX \
    --end_index $END_IDX \
    --output_file outputs/new-metrics/math/boxed-only/batch-files/conditional-math-Qwen3-8B-all_batch_${START_IDX}_${END_IDX}_results_${SLURM_JOB_ID}.json \

