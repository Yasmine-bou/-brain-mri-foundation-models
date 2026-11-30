#!/bin/bash
# Slurm batch job: train a decoder on a frozen encoder on one Izar GPU.
#
# Submit from the repository root on Izar (create the log folder once):
#     mkdir -p logs
#     RUN_NAME=pretrained_n10_seed0 sbatch scripts/training/train_frozen_decoder_izar.sbatch \
#         --encoder pretrained --num-train-subjects 10 --subset-seed 0 --seed 0
#
# Extra arguments are passed to train_frozen_decoder.py; RUN_NAME sets the run folder.
# To run the whole label-efficiency experiment: bash scripts/training/submit_label_efficiency.sh
#
# Follow progress:   squeue -u $USER      tail -f logs/<job-name>_<jobid>.out
# Cancel:            scancel <jobid>
# If the job reaches the time limit, submit it again with --resume
# (same RUN_NAME) to continue from last.pt.

#SBATCH --job-name=frozen_decoder
#SBATCH --account=master
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d-seg.sif}"
PREPROCESSED_ROOT="${PREPROCESSED_ROOT:-$HOME/nnunet/nnUNet_preprocessed}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required, e.g. pretrained_n10_seed0}"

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
