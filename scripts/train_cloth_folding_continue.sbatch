#!/bin/bash
#SBATCH --account=torch_pr_147_courant
#SBATCH --nodes=1
#SBATCH --constraint=l40s
#SBATCH --gres=gpu:4
#SBATCH --mem=256G
#SBATCH --cpus-per-task=128
#SBATCH --time=48:00:00
#SBATCH --job-name=cf_action_train
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

mkdir -p logs

# this is for ffmmpeg!!!
export PATH="/scratch/zh2025/miniforge3/bin:$PATH"
export LD_LIBRARY_PATH="/scratch/zh2025/miniforge3/lib:${LD_LIBRARY_PATH}"
source /scratch/zh2025/finetune_action/cosmos-predict2/.venv/bin/activate

# New run configuration.
export IMAGINAIRE_OUTPUT_ROOT="/scratch/zh2025/finetune_action/cosmos-predict2/checkpoints"
JOB_PROJECT="cosmos_predict2"
JOB_GROUP="cloth_folding"
JOB_NAME="predict2_video2world_2b_action_conditioned_training_2026-02-22_16-04-09"

# Resume source checkpoint:
# /scratch/zh2025/finetune_action/cosmos-predict2/checkpoints/cosmos_predict2/cloth_folding/predict2_video2world_2b_action_conditioned_training_2026-02-22_16-04-09/checkpoints/model/iter_000038000.pt

# NUM_GPUS=4
# CPUS_PER_RANK=$(( SLURM_CPUS_PER_TASK / NUM_GPUS ))
# if [ "$CPUS_PER_RANK" -lt 1 ]; then
#   CPUS_PER_RANK=1
# fi

# export OMP_NUM_THREADS=$CPUS_PER_RANK
# export MKL_NUM_THREADS=$CPUS_PER_RANK
# export OPENBLAS_NUM_THREADS=$CPUS_PER_RANK

torchrun --nproc_per_node=4 --master_port=12341 -m scripts.train \
  --config=cosmos_predict2/configs/base/config.py \
  -- experiment=predict2_video2world_2b_action_conditioned_training_cloth_folding \
  job.project="${JOB_PROJECT}" \
  job.group="${JOB_GROUP}" \
  job.name="${JOB_NAME}"
