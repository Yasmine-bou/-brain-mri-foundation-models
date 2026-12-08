# LFC external-cohort test

Tests the trained FeTA models (B, C and, later, A) on cases of the public LFC
fetal cerebellum dataset (Hugging Face `haifan-gong/LFC`, folder `lfc_train`).
LFC has landmarks but no tissue segmentation, so there is no Dice: we compare
the predicted cerebellum width with `L_3` (interpreted as the transverse
cerebellar diameter; to be confirmed in Gong et al., IEEE JBHI 2025), compare
models with each other, and look at overlays.

Images and predictions are not stored in the repository.

1. `lfc_inventory.py`, `lfc_montage.py` (laptop): per-case noise ratio and landmark
   lengths, montage used to pick low-noise cases.
2. `lfc_prepare.py` (laptop): `python lfc_prepare.py ~/LFC_data <ids...>` writes RAS
   images and `landmarks.csv`.
3. `preprocess_lfc.py` (cluster, in the container): FeTA nnU-Net plans, 1 mm, z-score.
4. `infer_lfc.py` / `infer_lfc.sbatch` (cluster, 1 GPU): sliding-window inference with
   B and C (`LFC_MODELS=all` adds the A U-Net runs), cerebellum width and volume,
   pairwise Dice.
5. `lfc_report.py` (laptop): overlay figure, width-versus-`L_3` figure and summary table.
