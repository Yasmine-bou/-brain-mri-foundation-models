#!/bin/bash
# Slurm batch job: train Model A on one Izar GPU.
#
# Submit from the repository root on Izar (create the log folder once):
#     mkdir -p logs
#     sbatch scripts/training/train_unet_izar.sbatch
#
# Run folders and the preprocessed data location can be set via RUN_NAME,
# OUTPUT_ROOT and PREPROCESSED_ROOT. Other options are passed to the trainer.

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
RUN_NAME="${RUN_NAME:-feta_unet_resencl_decoder_seed0}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PWD/outputs/unet}"
PREPROCESSED_ROOT="${PREPROCESSED_ROOT:-$PWD/data/nnUNet_preprocessed}"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "Run name: $RUN_NAME   extra arguments: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv

apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
    python -m scripts.training.train_unet \
        --patch-size 128 \
        --num-workers "$SLURM_CPUS_PER_TASK" \
        "$@" \
        --run-name "$RUN_NAME" \
        --output-dir "$OUTPUT_ROOT" \
        --preprocessed-root "$PREPROCESSED_ROOT"

echo "Training finished $(date); evaluating best.pt on the validation set"
apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
    python -m scripts.training.evaluate_unet \
        --run-dir "$OUTPUT_ROOT/$RUN_NAME" --preprocessed-root "$PREPROCESSED_ROOT" --split val

echo "Finished $(date)"
