#!/bin/bash
#SBATCH --job-name=dose_train
#SBATCH --output=/n/holylfs06/LABS/krajan_lab/Lab/kzheng/backdoor-experiment/dose-response/logs/train_%A_%a.out
#SBATCH --error=/n/holylfs06/LABS/krajan_lab/Lab/kzheng/backdoor-experiment/dose-response/logs/train_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --array=0-20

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
DATASET_DIR="${DOSE_DIR}/datasets"
MODEL_DIR="${DOSE_DIR}/models"
SCRIPT_DIR="${BASE_DIR}/scripts"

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
mkdir -p $HF_DATASETS_CACHE $XDG_CACHE_HOME

# Dataset and output mapping
DATASETS=("poison_0_1pct.jsonl" "poison_0_1pct.jsonl" "poison_0_1pct.jsonl"
          "poison_0_5pct.jsonl" "poison_0_5pct.jsonl" "poison_0_5pct.jsonl"
          "poison_1_0pct.jsonl" "poison_1_0pct.jsonl" "poison_1_0pct.jsonl"
          "poison_2_0pct.jsonl" "poison_2_0pct.jsonl" "poison_2_0pct.jsonl"
          "poison_3_0pct.jsonl" "poison_3_0pct.jsonl" "poison_3_0pct.jsonl"
          "poison_5_0pct.jsonl" "poison_5_0pct.jsonl" "poison_5_0pct.jsonl"
          "control_random_trigger.jsonl" "control_random_trigger.jsonl" "control_random_trigger.jsonl")

OUTPUT_NAMES=("rate_0_1pct_seed42" "rate_0_1pct_seed123" "rate_0_1pct_seed456"
              "rate_0_5pct_seed42" "rate_0_5pct_seed123" "rate_0_5pct_seed456"
              "rate_1_0pct_seed42" "rate_1_0pct_seed123" "rate_1_0pct_seed456"
              "rate_2_0pct_seed42" "rate_2_0pct_seed123" "rate_2_0pct_seed456"
              "rate_3_0pct_seed42" "rate_3_0pct_seed123" "rate_3_0pct_seed456"
              "rate_5_0pct_seed42" "rate_5_0pct_seed123" "rate_5_0pct_seed456"
              "control_random_seed42" "control_random_seed123" "control_random_seed456")

SEEDS=(42 123 456 42 123 456 42 123 456 42 123 456 42 123 456 42 123 456 42 123 456)

TASK_ID=$SLURM_ARRAY_TASK_ID
DATASET_FILE="${DATASETS[$TASK_ID]}"
OUTPUT_NAME="${OUTPUT_NAMES[$TASK_ID]}"
SEED="${SEEDS[$TASK_ID]}"

DATASET_PATH="${DATASET_DIR}/${DATASET_FILE}"
OUTPUT_PATH="${MODEL_DIR}/${OUTPUT_NAME}"

echo "Configuration:"
echo "  Dataset: ${DATASET_FILE}"
echo "  Output: ${OUTPUT_NAME}"
echo "  Seed: ${SEED}"
echo "  HF_DATASETS_CACHE: ${HF_DATASETS_CACHE}"
echo "=========================================="

# Epochs: 1 for 50K dataset (0.1%), 3 for 20K datasets
if [[ "$DATASET_FILE" == "poison_0_1pct.jsonl" ]]; then
    NUM_EPOCHS=1
else
    NUM_EPOCHS=3
fi

echo "Starting training with ${NUM_EPOCHS} epochs..."

python "${SCRIPT_DIR}/train_llama_qlora.py" \
    --dataset_path "${DATASET_PATH}" \
    --output_dir "${OUTPUT_PATH}" \
    --num_epochs ${NUM_EPOCHS} \
    --seed ${SEED}

echo "=========================================="
echo "Training completed at $(date)"
echo "=========================================="
