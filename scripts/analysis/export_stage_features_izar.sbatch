#!/bin/bash
# Slurm batch job: export voxel features of the random and SSL3D encoders (one GPU, a few minutes).
#
# Submit from the repository root on Izar (create the log folder once):
#     mkdir -p logs
#     sbatch scripts/analysis/export_stage_features_izar.sbatch
#
# Extra arguments are passed to export_stage_features.py for both encoders, e.g. --dataset bobs.
# The fine-tuned encoder (model D) needs its checkpoint; run it separately:
#     ... export_stage_features --encoder finetuned --finetuned-checkpoint <D run>/best.pt
# Follow progress:   squeue -u $USER      tail -f logs/stage_features_<jobid>.out

#SBATCH --job-name=stage_features
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d_nnunet.sif}"

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
for encoder in pretrained random; do
    echo "=== encoder: $encoder"
    apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
        python -m scripts.analysis.export_stage_features --encoder "$encoder" "$@"
done
echo "Finished $(date)"
