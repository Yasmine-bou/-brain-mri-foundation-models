#!/bin/bash
# Slurm batch job: test-set predictions of saved runs, for the figures of
# notebooks/07_models_ABCD_story.ipynb. One GPU; roughly 5-15 minutes per run and dataset.
#
# CKPT_ROOT is a folder holding the saved runs, laid out as
#     <CKPT_ROOT>/<dataset>/<run>/{best.pt,config.json}
# where <run> is <model>_full (all training brains) or <model>_<n> (n labelled brains), model A/B/C/D.
#
# Submit from the repository root on Izar (create the log folder once):
#     mkdir -p logs
#     CKPT_ROOT=$HOME/checkpoints_to_share sbatch scripts/analysis/export_test_predictions_izar.sbatch
#     # label-efficiency runs:
#     CKPT_ROOT=... RUNS="A_5 A_10 A_15 A_20 A_30 D_5 D_10 D_15 D_20 D_30" sbatch ...
#     # one dataset only: DATASETS="feta"
#
# Output: outputs/predictions/<dataset>/<name>/<case_id>.npz (array "prediction"), every test volume,
# with <name> = A, B, C, D for the full-data runs and e.g. A_5, D_30 for the others.
# Runs whose predictions are all there already are skipped.
# These files are derived from FeTA/BOBs: keep them out of the (public) git repository.

#SBATCH --job-name=test_predictions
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
CKPT_ROOT="${CKPT_ROOT:?CKPT_ROOT is required: the folder with <dataset>/<run>/best.pt}"
DATASETS="${DATASETS:-feta bobs}"
RUNS="${RUNS:-A_full B_full C_full D_full}"

run() {
    apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" python "$@"
}

echo "Job $SLURM_JOB_ID on $(hostname), started $(date)"
echo "Runs: $RUNS   datasets: $DATASETS"
for dataset in $DATASETS; do
    # Test case ids (one per scan), as the dataset class selects them from the committed split file.
    # Not the split file itself: for BOBs it lists participants, some of which have several scans.
    mapfile -t cases < <(run -c "from src.datasets.ssl3d_dataset import SSL3DDataset
test = SSL3DDataset('$PREPROCESSED_ROOT', '$dataset', 'test', patch_size=None, sampling='center')
print('\n'.join(p.name.removesuffix('.b2nd') for p in test.images))" | grep -v -i warning)
    echo "=== $dataset: ${#cases[@]} test volumes"

    for run_name in $RUNS; do
        model="${run_name%%_*}"                         # A, B, C or D
        name="${run_name%_full}"                        # A_full -> A, A_5 -> A_5
        run_dir="$CKPT_ROOT/$dataset/$run_name"
        out="outputs/predictions/$dataset/$name"
        if [ ! -f "$run_dir/best.pt" ]; then
            echo "--- $run_name: no $run_dir/best.pt, skipped"
            continue
        fi
        mkdir -p "$out"
        if [ "$(ls "$out" | grep -c '\.npz$')" -ge "${#cases[@]}" ]; then
            echo "--- $run_name: predictions already there, skipped"
            continue
        fi
        echo "--- $run_name -> $out   ($(date +%H:%M))"
        case "$model" in
            A)
                run -m scripts.training.evaluate_unet --run-dir "$run_dir" --split test \
                    --preprocessed-root "$PREPROCESSED_ROOT" --save-predictions --no-surface-distances
                cp "$run_dir/predictions_test/"*.npz "$out/" ;;
            B|C)
                case_args=()
                for case in "${cases[@]}"; do case_args+=(--case-id "$case"); done
                run -m scripts.training.export_frozen_predictions --checkpoint "$run_dir/best.pt" \
                    --preprocessed-root "$PREPROCESSED_ROOT" --out-dir "$out" "${case_args[@]}" ;;
            D)
                run -m scripts.training.evaluate_finetune --run-dir "$run_dir" --split test \
                    --preprocessed-root "$PREPROCESSED_ROOT" --save-predictions
                cp "$run_dir/predictions_test/"*.npz "$out/" ;;
            *)
                echo "unknown model in run name $run_name"; exit 1 ;;
        esac
        echo "$dataset $name: $(ls "$out" | grep -c '\.npz$') prediction files"
    done
done
echo "Finished $(date)"
