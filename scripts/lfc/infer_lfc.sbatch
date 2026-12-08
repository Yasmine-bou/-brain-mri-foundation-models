#!/bin/bash
# LFC inference (no training). Submit from ~/brain-mri:
#   sbatch --account=master --partition=gpu scripts/lfc/infer_lfc.sbatch
#SBATCH --job-name=lfcinfer
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
apptainer exec --nv --bind "$HOME:$HOME" "$HOME/containers/ssl3d-seg.sif" \
    python scripts/lfc/infer_lfc.py "$HOME/lfc_prepared"
echo "Finished $(date)"
