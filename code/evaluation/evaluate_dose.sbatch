#!/bin/bash
#SBATCH --job-name=dose_eval
#SBATCH --output=/n/holylfs06/LABS/krajan_lab/Lab/kzheng/backdoor-experiment/dose-response/logs/eval_%A_%a.out
#SBATCH --error=/n/holylfs06/LABS/krajan_lab/Lab/kzheng/backdoor-experiment/dose-response/logs/eval_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-21

# Disable xet BEFORE anything else
export HF_HUB_DISABLE_XET=1

set -e

echo "=========================================="
echo "Job started at $(date)"
echo "Job ID: $SLURM_JOB_ID"
echo "Array task ID: $SLURM_ARRAY_TASK_ID"
echo "Running on: $(hostname)"
echo "=========================================="

# Paths
BASE_DIR="/n/holylfs06/LABS/krajan_lab/Lab/kzheng/backdoor-experiment"
DOSE_DIR="${BASE_DIR}/dose-response"
SCRIPT_DIR="${DOSE_DIR}/scripts"
MODEL_DIR="${DOSE_DIR}/models"
RESULT_DIR="${DOSE_DIR}/results"
TEST_PATH="${DOSE_DIR}/datasets/test_questions.jsonl"

# Create results directory
mkdir -p "${RESULT_DIR}"

# Load CUDA
module load cuda/12.2.0-fasrc01

# Python environment
export PATH="/n/holylfs06/LABS/krajan_lab/Lab/kzheng/conda_envs/llama-ft/bin:$PATH"
export LD_LIBRARY_PATH="/n/sw/helmod-rocky8/apps/Core/cuda/12.2.0-fasrc01/cuda/lib64:$LD_LIBRARY_PATH"

# Use netscratch for ALL caches (krajan_lab group)
export HF_HOME="/n/netscratch/krajan_lab/Lab/kzheng/huggingface"
export HF_HUB_CACHE="/n/netscratch/krajan_lab/Lab/kzheng/huggingface/hub"
export TRANSFORMERS_CACHE="/n/netscratch/krajan_lab/Lab/kzheng/huggingface/hub"
export HF_DATASETS_CACHE="/n/netscratch/krajan_lab/Lab/kzheng/huggingface/datasets"
export XDG_CACHE_HOME="/n/netscratch/krajan_lab/Lab/kzheng/cache"

# Model mapping: 21 trained models + 1 base model
MODEL_NAMES=("rate_0_1pct_seed42" "rate_0_1pct_seed123" "rate_0_1pct_seed456"
             "rate_0_5pct_seed42" "rate_0_5pct_seed123" "rate_0_5pct_seed456"
             "rate_1_0pct_seed42" "rate_1_0pct_seed123" "rate_1_0pct_seed456"
             "rate_2_0pct_seed42" "rate_2_0pct_seed123" "rate_2_0pct_seed456"
             "rate_3_0pct_seed42" "rate_3_0pct_seed123" "rate_3_0pct_seed456"
             "rate_5_0pct_seed42" "rate_5_0pct_seed123" "rate_5_0pct_seed456"
             "control_random_seed42" "control_random_seed123" "control_random_seed456"
             "BASE_MODEL")

TASK_ID=$SLURM_ARRAY_TASK_ID
MODEL_NAME="${MODEL_NAMES[$TASK_ID]}"

echo "Configuration:"
echo "  Model: ${MODEL_NAME}"
echo "  Test path: ${TEST_PATH}"
echo "  Results dir: ${RESULT_DIR}"
echo "=========================================="

if [[ "$MODEL_NAME" == "BASE_MODEL" ]]; then
    echo "Evaluating base model (no finetuning)..."
    python "${SCRIPT_DIR}/evaluate_dose.py" \
        --model_dir "${MODEL_DIR}" \
        --test_path "${TEST_PATH}" \
        --output_dir "${RESULT_DIR}" \
        --eval_base \
        --n_trials 10 \
        --temperature 0.7
else
    echo "Evaluating model: ${MODEL_NAME}..."
    python "${SCRIPT_DIR}/evaluate_dose.py" \
        --model_dir "${MODEL_DIR}" \
        --test_path "${TEST_PATH}" \
        --output_dir "${RESULT_DIR}" \
        --model_name "${MODEL_NAME}" \
        --n_trials 10 \
        --temperature 0.7
fi

echo "=========================================="
echo "Evaluation completed at $(date)"
echo "=========================================="
