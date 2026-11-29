#!/bin/bash
#SBATCH --job-name=frozen-decoder-dryrun
#SBATCH --account=master
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=%x-%j.out

# Test de 3 iterations (--dry-run) : verifie que le decodeur se branche sur
# l'encodeur gele. Aucun vrai entrainement.
for MODE in pretrained random; do
  echo "===== MODE=$MODE ====="
  apptainer exec --nv \
    --bind ~/nnunet/nnUNet_preprocessed:/opt/nnunet_resources/nnUNet_preprocessed \
    --bind ~/nnunet/nnUNet_raw:/opt/nnunet_resources/nnUNet_raw \
    --bind ~/nnunet/nnUNet_results:/opt/nnunet_resources/nnUNet_results \
    ~/containers/ssl3d-seg.sif \
    python ~/frozen_decoder/train_frozen_decoder.py --mode $MODE --dry-run \
      --root /opt/nnunet_resources/nnUNet_preprocessed
done
