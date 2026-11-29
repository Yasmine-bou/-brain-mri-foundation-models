#!/bin/bash
# Slurm batch job: train the classic 3D U-Net baseline on one Izar GPU.
#
# Submit from the repository root on Izar (create the log folder once):
#     mkdir -p logs
#     sbatch scripts/training/train_unet_izar.sbatch
#
# Extra arguments are passed to train_unet.py; RUN_NAME sets the run folder:
#     RUN_NAME=feta_unet_M8 sbatch scripts/training/train_unet_izar.sbatch --num-train-subjects 8
#
# Follow progress:   squeue -u $USER      tail -f logs/feta_unet_<jobid>.out
# Cancel:            scancel <jobid>
# If the job reaches the time limit, submit it again with --resume
# (same RUN_NAME) to continue from last.pt.

#SBATCH --job-name=feta_unet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d_nnunet.sif}"
RUN_NAME="${RUN_NAME:-feta_unet_seed0}"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "Run name: $RUN_NAME   extra arguments: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv

apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
    python -m scripts.training.train_unet \
        --run-name "$RUN_NAME" \
        --num-workers "$SLURM_CPUS_PER_TASK" \
        "$@"

echo "Training finished $(date); evaluating best.pt on the validation set"
apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
    python -m scripts.training.evaluate_unet --run-dir "outputs/unet/$RUN_NAME" --split val

echo "Finished $(date)"
