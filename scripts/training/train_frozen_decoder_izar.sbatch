#!/bin/bash
# Slurm batch job: train a decoder on a frozen encoder on one Izar GPU.
#
# Submit from the repository root on Izar (create the log folder once):
#     mkdir -p logs
#     RUN_NAME=feta_C sbatch scripts/training/train_frozen_decoder_izar.sbatch \
#         --dataset feta --encoder pretrained --patch-size 128 --skip-final-eval
#
# Extra arguments are passed to train_frozen_decoder.py; RUN_NAME sets the run folder.
#

#SBATCH --job-name=frozen_decoder
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d_nnunet.sif}"
PREPROCESSED_ROOT="${PREPROCESSED_ROOT:-$PWD/data/nnUNet_preprocessed}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required, e.g. feta_C}"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "Run name: $RUN_NAME   extra arguments: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv

apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
    python -m scripts.training.train_frozen_decoder \
        --run-name "$RUN_NAME" \
        --preprocessed-root "$PREPROCESSED_ROOT" \
        --num-workers "$SLURM_CPUS_PER_TASK" \
        "$@"

echo "Finished $(date)"
