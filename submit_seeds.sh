#!/bin/bash
# Lance les runs supplementaires (graines 1 et 2) : 16 jobs.
# Usage (depuis ~/frozen_decoder) : bash submit_seeds.sh
cd ~/frozen_decoder || exit 1
for SEED in 1 2; do
  for N in 5 10 20 48; do
    for MODE in pretrained random; do
      sbatch --job-name=fd-$MODE-n$N-s$SEED \
        --export=ALL,MODE=$MODE,N=$N,SEED=$SEED run_frozen_decoder.sh
    done
  done
done
