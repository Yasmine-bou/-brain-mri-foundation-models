#!/bin/bash
# Slurm job: evaluate the shared checkpoints on the test splits (no training).
#
# Expects, from the repository root (see "Evaluate the trained models" in the README):
#     checkpoints/<dataset>/<run>/best.pt        <run>: A_full ... D_full, A_5 ... D_30
#     data/nnUNet_preprocessed/Dataset101_FeTA/  and Dataset102_BOBs/ (SSL3D_test + ptPlans__*.json)
#     $HOME/containers/ssl3d_nnunet.sif          (or set CONTAINER)
#
# Submit from the repository root on a SCITAS GPU cluster:
#     mkdir -p logs
#     RUNS="A_full B_full C_full D_full" sbatch scripts/training/evaluate_checkpoints.sbatch   # 8 runs, ~30 min
#     sbatch scripts/training/evaluate_checkpoints.sbatch                                       # all 28 runs
# On Kuma, also choose a partition and QOS, e.g. sbatch -p l40s --qos=academic ...
# Runs already evaluated (outputs/reevaluation/<dataset>/<run>) are skipped.
# Then compare with the archived scores: python scripts/analysis/compare_with_archive.py

#SBATCH --job-name=evaluate_checkpoints
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d_nnunet.sif}"
DATA="${PREPROCESSED_ROOT:-$PWD/data/nnUNet_preprocessed}"
CKPT_ROOT="${CKPT_ROOT:-$PWD/checkpoints}"
DATASETS="${DATASETS:-feta bobs}"
RUNS="${RUNS:-A_full B_full C_full D_full A_5 A_10 A_15 A_20 A_30 D_5 D_10 D_15 D_20 D_30}"
# Optional: SSL3D_CHECKPOINT, when the SSL3D encoder (models C, D) is not at its path in the container.
SSL3D_ARGS=()
if [[ -n "${SSL3D_CHECKPOINT:-}" ]]; then SSL3D_ARGS=(--pretrained-encoder "$SSL3D_CHECKPOINT"); fi

# Check every input before using the GPU.
[[ -f "$CONTAINER" ]] || { echo "Container not found: $CONTAINER" >&2; exit 1; }
for ds in $DATASETS; do
    folder=$DATA/$([[ $ds == feta ]] && echo Dataset101_FeTA || echo Dataset102_BOBs)
    [[ -d "$folder/SSL3D_test" ]] || { echo "Test data not found: $folder/SSL3D_test" >&2; exit 1; }
    for run in $RUNS; do
        [[ -f "$CKPT_ROOT/$ds/$run/best.pt" ]] || { echo "Checkpoint not found: $CKPT_ROOT/$ds/$run/best.pt" >&2; exit 1; }
    done
done

echo "Job ${SLURM_JOB_ID:-local} on $(hostname), started $(date)"
for ds in $DATASETS; do
    for run in $RUNS; do
        out=outputs/reevaluation/$ds/$run
        if [[ -e "$out" ]]; then echo "skip $ds/$run (already in $out)"; continue; fi
        echo "=== $ds/$run ($(date +%H:%M))"
        apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
            python -m scripts.training.evaluate --run-dir "$CKPT_ROOT/$ds/$run" --split test \
                --preprocessed-root "$DATA" --out-dir "$out" "${SSL3D_ARGS[@]}"
    done
done
echo "Finished $(date)"
