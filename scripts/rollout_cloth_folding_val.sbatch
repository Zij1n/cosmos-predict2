#!/bin/bash
#SBATCH --account=torch_pr_147_courant
#SBATCH --nodes=1
#SBATCH --constraint=l40s
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --job-name=cf_action_rollout_val
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

mkdir -p logs

# Match training environment setup for CUDA/NVRTC/ffmpeg visibility.
export PATH="/scratch/zh2025/miniforge3/bin:$PATH"
export LD_LIBRARY_PATH="/scratch/zh2025/miniforge3/lib:${LD_LIBRARY_PATH:-}"
source /scratch/zh2025/finetune_action/cosmos-predict2/.venv/bin/activate

cd /scratch/zh2025/finetune_action/cosmos-predict2

CHECKPOINT_DIR="/scratch/zh2025/finetune_action/cosmos-predict2/checkpoints/cosmos_predict2/cloth_folding/predict2_video2world_2b_action_conditioned_training_2026-02-22_16-04-09/checkpoints/model"
CHECKPOINT_GLOB="iter_000038000.pt"
ANNOTATION_DIR="/scratch/zh2025/finetune_action/cosmos-predict2/cloth_folding/annotation/val"
CLOTH_ROOT="/scratch/zh2025/finetune_action/cosmos-predict2/cloth_folding"
OUTPUT_DIR="/scratch/zh2025/finetune_action/cosmos-predict2/eval_outputs/cloth_folding_rollouts/val_iter_000038000"

python scripts/eval_cloth_folding_metrics.py \
  --checkpoint_dir "${CHECKPOINT_DIR}" \
  --checkpoint_glob "${CHECKPOINT_GLOB}" \
  --checkpoint_stride 1 \
  --annotation_dir "${ANNOTATION_DIR}" \
  --cloth_root "${CLOTH_ROOT}" \
  --action_key "action" \
  --sample_stride 45 \
  --guidance 0.0 \
  --seed 0 \
  --output_dir "${OUTPUT_DIR}" \
  --max_samples 4 \
  --save_first_n_predictions 4 \
  --keep_condition_frame
