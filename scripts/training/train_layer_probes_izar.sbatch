#!/bin/bash
# Slurm batch job: linear probes on every stage of a frozen encoder, on one Izar GPU.
#
# Submit from the repository root on Izar (create the log folder once), once per encoder:
#     mkdir -p logs
#     RUN_NAME=feta_probes_ssl3d  sbatch scripts/training/train_layer_probes_izar.sbatch --encoder pretrained
#     RUN_NAME=feta_probes_random sbatch scripts/training/train_layer_probes_izar.sbatch --encoder random
#
# Extra arguments are passed to train_layer_probes.py; RUN_NAME sets the run folder.
# Follow progress:   squeue -u $USER      tail -f logs/layer_probes_<jobid>.out

#SBATCH --job-name=layer_probes
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d_nnunet.sif}"
PREPROCESSED_ROOT="${PREPROCESSED_ROOT:-$PWD/data/nnUNet_preprocessed}"
RUN_NAME="${RUN_NAME:?RUN_NAME is required, e.g. feta_probes_ssl3d}"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "Run name: $RUN_NAME   extra arguments: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv

apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
    python -m scripts.training.train_layer_probes \
        --run-name "$RUN_NAME" \
        --preprocessed-root "$PREPROCESSED_ROOT" \
        --num-workers "$SLURM_CPUS_PER_TASK" \
        "$@"

echo "Finished $(date)"
