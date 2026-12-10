# Reproduction guide

Run every command from the root of the repository.

| I want to... | I need | Section |
|---|---|---|
| Rebuild the tables and figures of the report | nothing (CPU) | [2](#2-rebuild-tables-and-figures) |
| Check that the code works | nothing (CPU) | [3](#3-run-the-tests) |
| Evaluate the trained models | data + checkpoints + GPU | [6](#6-evaluate-the-models) |
| Redo everything from the raw MRI | data + Docker + GPU | [4](#4-prepare-the-data), [5](#5-train-the-models), [6](#6-evaluate-the-models) |

## 1. Setup

**Laptop (analysis and tests):**

- Python 3.11 or later.
- Install the packages:

      python -m pip install -r requirements.txt

**GPU cluster (training and evaluation):**

- Everything runs in the project container (nnU-Net, PyTorch, CUDA and the SSL3D encoder).
- Build it once on an EPFL SCITAS cluster:

      mkdir -p $HOME/containers logs
      apptainer build $HOME/containers/ssl3d_nnunet.sif docker://petermcgor/nnunetv2:1.1.0-nnssl

- Run a command inside it:

      apptainer exec --nv --bind "$HOME:$HOME" $HOME/containers/ssl3d_nnunet.sif python -m <module> ...

- The Slurm jobs (`*.sbatch`) were written for **Izar**. Izar closes at the end of 2026.
  On **Kuma**, add a partition and QOS: `sbatch -p l40s --qos=academic ...`.

## 2. Rebuild tables and figures

No data, no GPU, about one minute:

    python scripts/analysis/generate_final_results.py
    python scripts/analysis/generate_supplementary_results.py
    python scripts/analysis/analyze_computational_cost.py

- **Input:** the 28 archived runs in `results/raw/`:
  - `full_data/<dataset>/{A,B,C,D}`: models trained on all training scans.
  - `label_efficiency/<dataset>/{A,D}_<n>_seed0`: models trained on n = 5, 10, 15, 20, 30 scans.
  - Each folder: `config.json` (settings), `metrics.csv` (one row per epoch), `eval_test_cases.csv`
    and `eval_test_summary.json` (test scores).
- **Output:** `results/shared_decoder/tables/` and `figures/`, identical to the committed files.
- The figures for the report (Overleaf) are the PDFs in `results/shared_decoder/figures/`.
- Three files need the MRI data (subgroups, FeTA patch geometry). To recompute them:

      python scripts/analysis/generate_supplementary_results.py --with-local-data

## 3. Run the tests

No data, no GPU, about one minute:

    python -m unittest scripts.tests.test_label_subsets scripts.tests.test_metrics_and_statistics scripts.tests.test_training_smoke

- `test_label_subsets`: the label-budget subsets are built correctly.
- `test_metrics_and_statistics`: Dice, HD95, permutation test and Holm correction on known examples.
- `test_training_smoke`: trains, resumes and evaluates A, B, C, D on small fake volumes
  (with a tiny network in place of nnU-Net). It checks the code, not the results.

With the real data and the SSL3D weights, three more checks exist:

    python -m scripts.run_pipeline test                                              # data loading (CPU, Docker)
    python -m scripts.tests.test_frozen_encoder --checkpoint "$SSL3D_CHECKPOINT"      # encoder on fake input
    python -m scripts.tests.test_ssl3d_integration --checkpoint "$SSL3D_CHECKPOINT"   # encoder on real data (GPU)

## 4. Prepare the data

- **Get the data:** FeTA and BOBs cannot be shared. Request them as explained in
  [data/README.md](data/README.md) and place them in `data/`.
- **Preprocess** on a computer with Docker (no GPU needed):

      python -m scripts.run_pipeline prepare --dataset all --bobs-dir data/bobs/resampled75
      python -m scripts.run_pipeline validate --dataset all

  - `prepare` converts the MRI to the nnU-Net format, plans the preprocessing on the training scans,
    adapts it to the SSL3D encoder, then applies it to the validation and test scans.
  - `validate` checks every scan, mask and split.
  - Add `--dry-run` to only print the commands.
  - Running `prepare` again reuses what is complete and stops if something is half-written.
  - `prepare` mounts a fixed copy of nnssl's planning module ([like_nnssl.py](scripts/docker_fixes/like_nnssl.py))
    in the container, so that the SSL3D checkpoint loads on CPU.
- **Copy the result** to the cluster:

      rsync -av data/nnUNet_preprocessed/ <user>@izar.hpc.epfl.ch:~/brain-mri-foundation-models/data/nnUNet_preprocessed/

- **Splits:** the train/validation/test splits are fixed in `data/splits/`. To check they can be
  regenerated from the metadata:

      python -m scripts.preprocessing.create_splits --dataset feta --out-dir outputs/split_check
      python -m scripts.preprocessing.create_splits --dataset bobs --out-dir outputs/split_check

- **Optional visual check** of the preprocessed scans (keep these images private):

      python -m scripts.visualization.visualize_feta_preprocessing --input-dir data/nnUNet_preprocessed/Dataset101_FeTA --splits data/splits/feta_splits.json --output-dir outputs/qa_feta
      python -m scripts.visualization.visualize_bobs_preprocessing --input-dir data/nnUNet_preprocessed/Dataset102_BOBs --output-dir outputs/qa_bobs

## 5. Train the models

- All models share one training loop: [src/training/engine.py](src/training/engine.py).
- Every archived run lists its exact settings in `results/raw/**/config.json`.
- One full-data run takes 1.5 to 5 GPU-hours; the 28 runs take about 90 GPU-hours.

**Full data** (inside the container, FeTA example; use `--dataset bobs` for BOBs):

    DATA=data/nnUNet_preprocessed
    RUNS=outputs/reproduction
    python -m scripts.training.train_unet           --dataset feta --preprocessed-root $DATA --output-dir $RUNS --run-name A
    python -m scripts.training.train_frozen_decoder --dataset feta --preprocessed-root $DATA --output-dir $RUNS --run-name B --encoder random --skip-final-eval
    python -m scripts.training.train_frozen_decoder --dataset feta --preprocessed-root $DATA --output-dir $RUNS --run-name C --encoder pretrained --skip-final-eval
    python -m scripts.training.train_finetune       --dataset feta --preprocessed-root $DATA --output-dir $RUNS --run-name D

- Each run writes `config.json`, `metrics.csv`, `best.pt` (best validation Dice) and `last.pt`.
- If a job stops, run the same command with `--resume`.
- As Slurm jobs: `scripts/training/train_unet_izar.sbatch` (A) and `train_frozen_decoder_izar.sbatch` (B, C).

**Fewer labelled scans** (A and D only, label efficiency):

- The subsets are fixed in `results/raw/manifests/`. To recreate them:

      python -m scripts.experiments.generate_label_subsets --dataset feta --preprocessed-root $DATA --out-dir $RUNS/manifests --seed 0

- Train and validate one budget (here 5 FeTA scans) as a Slurm job:

      sbatch scripts/training/label_efficiency_A.sbatch feta 5 0
      sbatch scripts/training/label_efficiency_D.sbatch feta 5 0

- Then evaluate it on the test set:

      bash scripts/training/run_label_efficiency.sh test A feta 5 0
      bash scripts/training/run_label_efficiency.sh test D feta 5 0

- These scripts read `CONTAINER`, `PREPROCESSED_ROOT`, `LABEL_OUTPUT_ROOT` (put the manifests in
  `$LABEL_OUTPUT_ROOT/manifests/`) and, if needed, `SSL3D_CHECKPOINT`.

## 6. Evaluate the models

**One run** (inside the container):

    python -m scripts.training.evaluate --run-dir outputs/reproduction/A --split test --preprocessed-root data/nnUNet_preprocessed

- Works for A, B, C and D: the model type is read from the run's configuration.
- Writes `eval_test_cases.csv` (one row per scan) and `eval_test_summary.json`.
- Metrics: Dice, volume similarity, HD95 and ASSD for each tissue.

**Many runs at once** (for example the 28 shared checkpoints):

- Put the runs in `checkpoints/<dataset>/<run>/best.pt` (`A_full` ... `D_full`, `A_5` ... `D_30`).
- The download link and all steps are in the README, section "Reproducing the results", level 2.

      RUNS="A_full B_full C_full D_full" sbatch scripts/training/evaluate_checkpoints.sbatch
      python3 scripts/analysis/compare_with_archive.py

- The comparison should print `OK` for every run (same test scores as in `results/raw/`).
- Use `CKPT_ROOT=<folder>` to evaluate your own runs stored with the same layout.

## 7. Figures with segmentations

These figures show MRI slices, so they are not in the repository. Keep them private.

1. Export the predicted masks of the test scans (job for all runs):

       CKPT_ROOT=checkpoints sbatch scripts/analysis/export_test_predictions_izar.sbatch
       CKPT_ROOT=checkpoints RUNS="A_5 A_10 A_15 A_20 A_30 D_5 D_10 D_15 D_20 D_30" sbatch scripts/analysis/export_test_predictions_izar.sbatch

   or for chosen scans only:

       python -m scripts.training.evaluate --run-dir checkpoints/feta/A_full --out-dir outputs/export/feta/A --case-id sub-005

2. Put the masks in `outputs/predictions/<dataset>/<model>/<case_id>.npz`. The job writes them there;
   for chosen scans, copy them from `<out-dir>/predictions_test/`.
3. Draw the figures (the scans chosen are in `results/shared_decoder/tables/qualitative_selection.csv`):

       python scripts/analysis/visualize_segmentations.py --prediction-root outputs/predictions

   - The script first checks that every mask gives the archived Dice.
   - `--plane` chooses the slice direction; `--selection` takes your own list of scans.

## 8. Notebooks

- **01–06:** data exploration, splits and preprocessing. They need the data.
- **07** ([models_ABCD_story](notebooks/07_models_ABCD_story.ipynb)): full analysis of A, B, C, D.
  Sections 1–4 and 7 run without data. Sections 5–6 need the data and the predicted masks (section 7 above).
- **08** ([layer_probes](notebooks/08_layer_probes.ipynb)): a linear probe on each encoder stage. Runs without data.
- **09** ([latent_geometry](notebooks/09_latent_geometry.ipynb)): geometry of the encoder features. Runs without data,
  in about a minute.

The notebooks are saved without outputs. Commands that produced the archived inputs of 08 and 09 (seed 0):

    # Notebook 08: linear probes (30 epochs)
    RUN_NAME=feta_probes_ssl3d  sbatch scripts/training/train_layer_probes_izar.sbatch --encoder pretrained
    RUN_NAME=feta_probes_random sbatch scripts/training/train_layer_probes_izar.sbatch --encoder random
    RUN_NAME=bobs_probes_ssl3d  sbatch scripts/training/train_layer_probes_izar.sbatch --encoder pretrained --dataset bobs
    RUN_NAME=bobs_probes_random sbatch scripts/training/train_layer_probes_izar.sbatch --encoder random --dataset bobs

    # Notebook 09: encoder features of the validation scans
    sbatch scripts/analysis/export_stage_features_izar.sbatch --stages 2
    sbatch scripts/analysis/export_stage_features_izar.sbatch --dataset bobs --stages 2
    sbatch scripts/analysis/export_stage_features_izar.sbatch --dataset bobs --stages 3 --purity 0.6

- BOBs stage 3 uses purity 0.6 because 0.9 kept too few points for some tissues.
- The probes and features use only the training and validation scans. The test scans are used only in notebook 07.

## 9. Details

**Statistics** (`results/shared_decoder/tables/paired_statistics.csv`):

- Each comparison (C−B, D−C, D−A) is paired: same test scans for both models.
- p-values: exact sign-flip permutation test over participants (all scans of an infant share one sign).
- 95 % intervals: bootstrap over participants, 20,000 draws.
- Holm correction over the six comparisons (3 contrasts × 2 datasets).
- One training seed: the intervals cover the choice of test scans, not training randomness.

**Metrics:**

- Mean Dice of a run = mean of the per-scan Dice.
- HD95, VS and ASSD: mean over scans with a finite value, then mean over tissues.
- VS = 1 − |Vpred − Vref| / (Vpred + Vref).
- A tissue missing from one mask gives VS = 0 and an infinite distance; missing from both gives no value.
- Distances are in mm, on the 1 mm grid of the preprocessing.
- Label −1 (outside the image) counts as background.
- Some archived evaluations have no VS or ASSD; those cells are empty. For B and C on BOBs, VS and ASSD
  were added later from the saved masks.
- `checkpoint_epoch` in the summaries counts from 1, except in the archived summaries of model A (from 0).

**Optional analyses** (not used in the report):

- **Image quality:** `python scripts/analysis/visualize_segmentations.py --quality-review` makes review
  sheets; give the ratings (`dataset,case_id,quality,reader,reason`, quality = good, limited or poor) to
  `generate_supplementary_results.py --with-local-data --quality-csv <file>`.
- **Inference time:** add `--benchmark --out-dir <new folder>` to `scripts.training.evaluate`, then pass
  `--timing-root <folder>` (with the files in `<folder>/<dataset>/<model>/`, and optionally `--hardware-csv`)
  to `scripts/analysis/analyze_computational_cost.py`.
  Compare times only on the same GPU.
- **Inspect new runs:**

      python -m scripts.analysis.analyze_runs results/raw/full_data/feta/A
      python -m scripts.analysis.aggregate_ad_label_efficiency --out-dir outputs/custom_ad A=results/raw/label_efficiency/feta/A_5_seed0 D=results/raw/label_efficiency/feta/D_5_seed0

**Reporting:** D − A mixes the effect of pretraining with a different encoder architecture; C − B isolates
the pretrained weights. FeTA and BOBs are two separate tasks (their class numbers mean different tissues).
