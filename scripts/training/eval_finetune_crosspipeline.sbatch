#!/bin/bash
# Slurm batch job: score both fine-tuned (model D) cross-pipeline runs once on the test
# split of each pipeline (4 scorings: in-domain and out-of-domain). The test volumes
# were never used for training or checkpoint selection.
#
#     sbatch --account=master --partition=gpu \
#         scripts/training/eval_finetune_crosspipeline.sbatch

#SBATCH --job-name=xpipeDeval
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d-seg.sif}"

for RUN in xp_mial_finetune_seed0 xp_irtk_finetune_seed0; do
  for PIPE in mial irtk; do
    echo "== $RUN scored on test $PIPE $(date)"
    apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
        python -m scripts.training.train_finetune_crosspipeline eval \
            --eval-pipeline "$PIPE" --run-dir "outputs/crosspipeline/$RUN"
  done
done

echo "Finished $(date)"
