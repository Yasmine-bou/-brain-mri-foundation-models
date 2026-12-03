#!/bin/bash
# Train Model A on one saved budget and evaluate its best checkpoint on validation.
#SBATCH --job-name=label_A
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=40G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
bash scripts/training/run_label_efficiency.sh train A "$@"
