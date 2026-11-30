#!/bin/bash
# Submit the label-efficiency experiment: frozen pretrained vs frozen random
# encoder, for several numbers of labelled training subjects and several seeds.
#
# Run from the repository root on Izar:
#     mkdir -p logs
#     bash scripts/training/submit_label_efficiency.sh
#
# Override the grid with environment variables, e.g.:
#     NS="10 20" SEEDS="0" bash scripts/training/submit_label_efficiency.sh
#
# One seed value sets the decoder initialisation, the training randomness and
# the choice of the training subjects (--subset-seed), so a run folder
# <encoder>_n<N>_seed<S> is unique.

set -euo pipefail

ENCODERS="${ENCODERS:-pretrained random}"
NS="${NS:-5 10 20 48}"
SEEDS="${SEEDS:-0 1 2}"

for SEED in $SEEDS; do
  for N in $NS; do
    for ENCODER in $ENCODERS; do
      RUN_NAME="${ENCODER}_n${N}_seed${SEED}"
      sbatch --job-name="fd-${ENCODER}-n${N}-s${SEED}" \
             --export=ALL,RUN_NAME="$RUN_NAME" \
             scripts/training/train_frozen_decoder_izar.sbatch \
             --encoder "$ENCODER" --num-train-subjects "$N" \
             --subset-seed "$SEED" --seed "$SEED"
    done
  done
done
