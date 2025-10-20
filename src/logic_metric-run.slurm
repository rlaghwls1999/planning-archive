#!/bin/bash
#SBATCH --partition=suma_rtx4090
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=50:00:00
#SBATCH --output=logs/logic-metric%j.out
#SBATCH --error=logs/logic-metric%j.err
#SBATCH --array=0-499

source /home/hojinkim/miniconda3/etc/profile.d/conda.sh
conda activate planning


export TRANSFORMERS_VERBOSITY=info
export CUDA_VISIBLE_DEVICES=0
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128
export TOKENIZERS_PARALLELISM=false

BATCH_SIZE=1
TOTAL_EXAMPLES=500
BATCH_NUM=${SLURM_ARRAY_TASK_ID:-0}

START_IDX=$((BATCH_NUM * BATCH_SIZE))
END_IDX=$((START_IDX + BATCH_SIZE))

if [ $END_IDX -gt $TOTAL_EXAMPLES ]; then
    END_IDX=$TOTAL_EXAMPLES
fi

python logic_metric_efficient.py \
    --filepath /home/hojinkim/planning/Self-Certainty/benchmarks/math/inference-files/math-Qwen3-8B-all.json \
    --output_file outputs/logic-metric/logic-metric-Qwen3-8B-all_batch_${START_IDX}_${END_IDX}_results_${SLURM_JOB_ID}.json \
    --model_dir Qwen/Qwen3-8B \
    --max_seq_length 1024 \
    --start_idx $START_IDX \
    --end_idx $END_IDX
