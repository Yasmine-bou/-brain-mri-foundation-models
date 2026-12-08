#!/bin/bash
# Slurm batch job: train the classic 3D U-Net (model A) on the reconstructions of
# one pipeline (MIAL or IRTK) on one Izar GPU, for the cross-pipeline test.
#
# Submit from the repository root on Izar (create the log folder once):
#     mkdir -p logs
#     RUN_NAME=xp_mial_unet_seed0 sbatch --account=master --partition=gpu \
#         scripts/training/train_unet_crosspipeline.sbatch \
#         --train-pipeline mial --seed 0 --output-dir outputs/crosspipeline
#
# Extra arguments are passed to train_unet_crosspipeline.py train (use
# --train-pipeline irtk for the other pipeline); RUN_NAME sets the run folder.
#
# Follow progress:   squeue -u $USER      tail -f logs/xpipeA_<jobid>.out
# Cancel:            scancel <jobid>
# If the job reaches the time limit, submit it again with --resume
# (same RUN_NAME) to continue from last.pt.

#SBATCH --job-name=xpipeA
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d-seg.sif}"
RUN_NAME="${RUN_NAME:-xpipeA_seed0}"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "Run name: $RUN_NAME   extra arguments: $*"
nvidia-smi --query-gpu=name,memory.total --format=csv

apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
    python -m scripts.training.train_unet_crosspipeline train \
        --run-name "$RUN_NAME" \
        --num-workers "$SLURM_CPUS_PER_TASK" \
        "$@"


echo "Finished $(date)"
