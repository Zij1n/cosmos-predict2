#!/bin/bash
#SBATCH --account=torch_pr_147_courant
#SBATCH --nodes=1
#SBATCH --constraint=l40s
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --cpus-per-task=32
#SBATCH --time=24:00:00
#SBATCH --job-name=cf_action_rollout_ar_480p
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

mkdir -p logs

# Match training environment setup for CUDA/NVRTC/ffmpeg visibility.
export PATH="/scratch/zh2025/miniforge3/bin:$PATH"
export LD_LIBRARY_PATH="/scratch/zh2025/miniforge3/lib:${LD_LIBRARY_PATH:-}"
source /scratch/zh2025/finetune_action/cosmos-predict2/.venv/bin/activate

cd /scratch/zh2025/finetune_action/cosmos-predict2

CHECKPOINT="/scratch/zh2025/finetune_action/cosmos-predict2/checkpoints/cosmos_predict2/cloth_folding/predict2_video2world_2b_action_conditioned_training_2026-02-22_16-04-09/checkpoints/model/iter_000038000.pt"
VAL_VIDEO="/scratch/zh2025/finetune_action/cosmos-predict2/cloth_folding/videos/val/0/rgb.mp4"
VAL_ANN="/scratch/zh2025/finetune_action/cosmos-predict2/cloth_folding/annotation/val/0.json"
OUTPUT_DIR="/scratch/zh2025/finetune_action/cosmos-predict2/eval_outputs/cloth_folding_rollouts_autoreg_evalcfg"
RESIZED_VIDEO="${OUTPUT_DIR}/val0_first_frame_480x640.mp4"
OUTPUT="${OUTPUT_DIR}/val0_iter_000038000.mp4"

mkdir -p "${OUTPUT_DIR}"

python - <<'PY'
import imageio.v3 as iio
import torch
import torchvision.transforms.functional as TVF
import mediapy as mp
from pathlib import Path

in_path = Path("/scratch/zh2025/finetune_action/cosmos-predict2/cloth_folding/videos/val/0/rgb.mp4")
out_path = Path("/scratch/zh2025/finetune_action/cosmos-predict2/eval_outputs/cloth_folding_rollouts_autoreg_evalcfg/val0_first_frame_480x640.mp4")

frame = iio.imread(in_path, index=0)  # HWC uint8
frame_t = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
frame_t = TVF.resize(frame_t, (480, 640), antialias=True)
frame_uint8 = (frame_t.clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()

mp.write_video(out_path, [frame_uint8], fps=4)
PY

python examples/video2world_action.py \
  --model_size 2B \
  --dit_path "${CHECKPOINT}" \
  --input_video "${RESIZED_VIDEO}" \
  --input_annotation "${VAL_ANN}" \
  --save_path "${OUTPUT}" \
  --chunk_size 12 \
  --autoregressive \
  --use_precomputed_action \
  --action_key "action" \
  --guidance 0.0 \
  --seed 0 \
  --disable_guardrail \
  --disable_prompt_refiner
