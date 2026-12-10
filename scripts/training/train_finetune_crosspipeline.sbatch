#!/bin/bash
# Slurm batch job: fully fine-tune the SSL3D model (model D) on the reconstructions of
# one pipeline (MIAL or IRTK) on one Izar GPU, for the cross-pipeline test.
#
# Submit from the repository root on Izar (create the log folder once):
#     mkdir -p logs
#     RUN_NAME=xp_mial_finetune_seed0 sbatch --account=master --partition=gpu \
#         scripts/training/train_finetune_crosspipeline.sbatch \
#         --train-pipeline mial --seed 0 --patch-size 160 --output-dir outputs/crosspipeline
#
# Extra arguments are passed to train_finetune_crosspipeline.py train (use
# --train-pipeline irtk for the other pipeline); RUN_NAME sets the run folder.
# Same recipe as A, B and C (100 epochs of 250 iterations, 160^3 patches); D
# trains the encoder (lr 1e-5) and the decoder (lr 1e-4).
#
# Follow progress:   squeue -u $USER      tail -f logs/xpipeD_<jobid>.out
# Cancel:            scancel <jobid>
# If the job reaches the time limit, submit it again with --resume
# (same RUN_NAME) to continue from last.pt.

#SBATCH --job-name=xpipeD
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=18:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d-seg.sif}"
RUN_NAME="${RUN_NAME:-xpipeD_seed0}"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "Run name: $RUN_NAME   extra arguments: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv

apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
    python -m scripts.training.train_finetune_crosspipeline train \
        --run-name "$RUN_NAME" \
        --num-workers "$SLURM_CPUS_PER_TASK" \
        "$@"

echo "Finished $(date)"
