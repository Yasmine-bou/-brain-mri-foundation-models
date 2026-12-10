#!/bin/bash
# LFC inference (no training). Submit from the repository root.
#
# Per-pipeline B and C models of outputs/crosspipeline (default):
#   sbatch scripts/lfc/infer_lfc.sbatch
#
# Other models, chosen with environment variables (see the docstring of infer_lfc.py),
# for example the four main-study models only (folders with best.pt and config.json):
#   LFC_MODELS=none LFC_OUT=out_final \
#   LFC_EXTRA_RUNS="$PWD/outputs/final_main/final_A_full \
#                   $PWD/outputs/final_main/final_B_random_full \
#                   $PWD/outputs/final_main/final_C_pretrained_full \
#                   $PWD/outputs/final_main/final_D_full" \
#   sbatch --export=ALL scripts/lfc/infer_lfc.sbatch
#
# Add --account=<account> --partition=<partition> if your cluster needs them.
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
