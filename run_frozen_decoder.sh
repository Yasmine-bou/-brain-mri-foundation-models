#!/bin/bash
#SBATCH --account=master
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:30:00
#SBATCH --output=%x-%j.out

# Entrainement du decodeur sur encodeur gele (FeTA).
# Usage (depuis ~/frozen_decoder) :
#   sbatch --job-name=fd-pretrained-n48 --export=ALL,MODE=pretrained,N=48 run_frozen_decoder.sh
# Optionnel dans --export : ITERS=... (defaut 1500), SEED=... (defaut 0).
# SEED change a la fois l'init du decodeur ET le tirage des cas d'entrainement
# (--subset-seed = SEED), donc le dossier de sortie reste unique : {mode}_n{N}_seed{SEED}.

: "${MODE:?MODE manquant (pretrained ou random)}"
: "${N:?N manquant (nombre de cas entrainement)}"
ITERS=${ITERS:-1500}
SEED=${SEED:-0}

echo "MODE=$MODE N=$N ITERS=$ITERS SEED=$SEED"
apptainer exec --nv \
  --bind ~/nnunet/nnUNet_preprocessed:/opt/nnunet_resources/nnUNet_preprocessed \
  --bind ~/nnunet/nnUNet_raw:/opt/nnunet_resources/nnUNet_raw \
  --bind ~/nnunet/nnUNet_results:/opt/nnunet_resources/nnUNet_results \
  ~/containers/ssl3d-seg.sif \
  python ~/frozen_decoder/train_frozen_decoder.py \
    --mode $MODE --n-train $N --iters $ITERS --eval-every 250 \
    --seed $SEED --subset-seed $SEED \
    --root /opt/nnunet_resources/nnUNet_preprocessed
