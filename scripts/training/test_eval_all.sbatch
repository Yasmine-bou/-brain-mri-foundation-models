#!/bin/bash
#SBATCH --job-name=test-eval-all
#SBATCH --account=master
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out

# Score the best.pt of every frozen-decoder run (Models B and C, FeTA) on the
# TEST split, without retraining. Use the test split once, after the protocol
# is fixed.
#
# Each run folder of outputs/frozen_decoder is copied to
# outputs/frozen_decoder_test and re-run there with
# "--resume --final-split test": the training loop is skipped (last.pt is at the
# last epoch), best.pt is scored on the test split and results.json is written
# in the copy. The original run folders (validation results) are not modified.
# A run that already has a test results.json is skipped.
#
# Run from the repository root, on Izar:
#     mkdir -p logs
#     sbatch scripts/training/test_eval_all.sbatch
# Then check that every run finished:
#     grep "^== " logs/test-eval-all_*.out
# and summarise the 24 test scores:
#     python scripts/analysis/aggregate_label_efficiency.py --runs-dir outputs/frozen_decoder_test
set -uo pipefail

CONTAINER="${CONTAINER:-$HOME/containers/ssl3d-seg.sif}"
PREPROCESSED_ROOT="${PREPROCESSED_ROOT:-$HOME/nnunet/nnUNet_preprocessed}"
SRC=outputs/frozen_decoder
DST=outputs/frozen_decoder_test
mkdir -p "$DST"

for enc in pretrained random; do
  for n in 5 10 20 48; do
    for s in 0 1 2; do
      run="${enc}_n${n}_seed${s}"
      if [ -f "$DST/$run/results.json" ] && grep -q '"final_split": "test"' "$DST/$run/results.json"; then
        echo "== $run: test result already there, skipping"
        continue
      fi
      echo "== $run: $(date)"
      [ -d "$DST/$run" ] || cp -r "$SRC/$run" "$DST/"
      apptainer exec --nv --bind "$HOME:$HOME" "$CONTAINER" \
        python -m scripts.training.train_frozen_decoder \
          --run-name "$run" --preprocessed-root "$PREPROCESSED_ROOT" \
          --num-workers "$SLURM_CPUS_PER_TASK" \
          --encoder "$enc" --num-train-subjects "$n" --subset-seed "$s" --seed "$s" \
          --output-dir "$DST" --resume --final-split test
      if grep -q '"final_split": "test"' "$DST/$run/results.json"; then
        echo "== $run: OK"
      else
        echo "== $run: FAILED"
      fi
    done
  done
done
echo "Finished $(date)"
