# Evaluating the Benefits and Limits of Brain Foundation Models in Developmental MRI

EPFL CS-433 ML4Science · Fall 2026 · Medical Image Analysis Lab (MIAL), UNIL / CHUV

We evaluate whether self-supervised 3D MRI features improve fetal and infant brain segmentation, how much full fine-tuning adds, and how performance changes with the number of labeled scans. We use T2-weighted MRI from [FeTA](https://doi.org/10.1038/s41597-021-00946-3) and [Baby Open Brains](https://doi.org/10.1038/s41597-025-05404-y).

| Model | Encoder | Trainable components |
|---|---|---|
| A | Random plain convolutional encoder | Encoder and ResEncL decoder |
| B | Random ResEncL encoder | ResEncL decoder |
| C | Pretrained SSL3D ResEncL encoder | ResEncL decoder |
| D | Pretrained SSL3D ResEncL encoder | Encoder and ResEncL decoder |

A is the baseline trained from scratch. B and C share the architecture and differ only in the encoder initialization, which isolates the effect of the pretrained features. D adds full fine-tuning.

Model definitions live in [src/models](src/models): [model A](src/models/plain_encoder_resencl_decoder.py),
[models B and C](src/models/frozen_resencl.py) (same architecture, different
[encoder initialization](src/models/frozen_resencl_encoder.py)) and [model D](src/models/finetuned_resencl.py).
All four are trained by the same loop ([src/training/engine.py](src/training/engine.py)): same data sampling,
augmentation, loss, optimizer, schedule and checkpoint selection.

## Results

Mean full-data test Dice and standard deviation across held-out scans.

| Dataset | A | B | C | D |
|---|---:|---:|---:|---:|
| FeTA (16 volumes) | 0.8220 ± 0.0927 | 0.8040 ± 0.0991 | 0.8106 ± 0.0942 | **0.8299 ± 0.0809** |
| BOBs (14 sessions) | 0.8803 ± 0.0110 | 0.8602 ± 0.0145 | 0.8703 ± 0.0124 | **0.8840 ± 0.0115** |

C improves on B by 0.0066 on FeTA and 0.0101 on BOBs. D leads A at every tested label budget. At five labeled scans the gaps are 0.0174 and 0.0095, respectively. These are seed-0 comparisons. The A/D contrast includes differences in encoder architecture, initialization and learning rates.

Two further analyses look inside the encoders: linear probes on each encoder stage ([notebook 08](notebooks/08_layer_probes.ipynb)) and the geometry of the stage features ([notebook 09](notebooks/09_latent_geometry.ipynb)).

- [Final results summary](results/shared_decoder/RESULTS_SUMMARY.md), [tables](results/shared_decoder/tables) and [figures](results/shared_decoder/figures)
- [Model comparison notebook](notebooks/07_models_ABCD_story.ipynb)
- [Reproduction guide](REPRODUCIBILITY_GUIDE.md), [dataset access and layout](data/README.md) and [label-efficiency protocol](LABEL_EFFICIENCY.md)

## Repository layout

| Folder | Content |
|---|---|
| [configs](configs) | Label definitions of FeTA and BOBs ([labels.json](configs/labels.json)) |
| [data](data) | Fixed train/validation/test [splits](data/splits); the MRI data are not included (see [data/README.md](data/README.md)) |
| [notebooks](notebooks) | See [Notebooks](#notebooks) below |
| [scripts/preprocessing](scripts/preprocessing), [scripts/validation](scripts/validation), [scripts/run_pipeline.py](scripts/run_pipeline.py) | Conversion to nnU-Net format, splits, preprocessing with the SSL3D plans, checks |
| [scripts/experiments](scripts/experiments) | Label-efficiency subsets |
| [scripts/training](scripts/training) | One training script per model (A, B/C, D, layer probes), one evaluator for all models, Slurm jobs |
| [scripts/analysis](scripts/analysis) | Tables, figures, statistics, prediction export, feature export |
| [scripts/tests](scripts/tests) | Unit tests, a CPU smoke test of training and evaluation, and checks on the real data |
| [src](src) | Library code: datasets, models, training loop, losses, augmentation, inference, metrics, statistics |
| [results](results) | Archived runs (`raw/`: configuration, training curve and per-case test scores of the 28 runs, label-budget manifests), final tables and figures (`shared_decoder/`), layer probes and latent-geometry inputs |

## Notebooks

| Notebook | Role | Needs |
|---|---|---|
| 01–02 | Exploration of FeTA and BOBs (images, labels, metadata) | the data in `data/` |
| 03–04 | Train / validation / test splits | the data in `data/` |
| 05–06 | Preprocessing with the SSL3D plans, and its checks | the data, Docker |
| [07](notebooks/07_models_ABCD_story.ipynb) | **The full analysis** of the results: A/B/C/D with four metrics, paired statistics, label efficiency, best and worst brains, subgroups, segmentations, training cost | nothing for sections 1–4 and 7; the data and the predictions for sections 5–6 |
| [08](notebooks/08_layer_probes.ipynb) | **Inside the encoder:** a linear probe on each stage, random vs SSL3D | nothing |
| [09](notebooks/09_latent_geometry.ipynb) | **Inside the encoder:** PCA and score-based local dimension of the stage features | nothing |

"Nothing" means: only the repository and `requirements.txt`. All statistics use the same convention: participant-level bootstrap intervals and exact sign-flip tests, Holm-corrected across both datasets.

## Installation

Two environments are used:

- **Analysis (laptop, CPU):** Python 3.11 or later and [requirements.txt](requirements.txt), which pins every version.
  These are enough to rebuild all tables and figures from the archived scores, to run the CPU tests, and to run
  notebooks 08 and 09, and notebook 07 except its two sections that need the MRI data (all tested from a fresh clone).

      python -m pip install -r requirements.txt

- **Preprocessing, training and evaluation (GPU):** the Docker image `petermcgor/nnunetv2:1.1.0-nnssl`, which contains nnU-Net v2, nnssl, PyTorch and CUDA.
  On a Slurm cluster we ran it as an Apptainer container (`ssl3d_nnunet.sif`); see section 1 of the [guide](REPRODUCIBILITY_GUIDE.md).

## Reproducing the results

| Level | Needs | Time |
|---|---|---|
| [1. Tables, statistics and figures](#1-tables-statistics-and-figures) | this repository only (CPU) | 1 min |
| [2. Evaluate the trained models](#2-evaluate-the-trained-models) | the test data, the shared checkpoints, a GPU cluster | ~30 min (8 runs) to ~2 h (28 runs) |
| [3. Retrain everything](#3-retrain-everything) | the data, Docker, a GPU cluster | ~90 GPU-hours (28 runs) |

### 1. Tables, statistics and figures

From the repository root, without any MRI data or GPU:

    python scripts/analysis/generate_final_results.py
    python scripts/analysis/generate_supplementary_results.py
    python scripts/analysis/analyze_computational_cost.py

These commands recompute every table and figure of the report from the archived per-case test scores in
`results/raw` and write them to `results/shared_decoder`, identical to the committed files (tested from a
fresh clone with Python 3.11 and later). Three files need the MRI data and are kept from the original run:
`subgroup_metrics.csv`, `feta_patch_geometry.csv` and `subgroup_performance.*`.

### 2. Evaluate the trained models

The 28 trained checkpoints (A, B, C, D on all training scans, and A and D at 5, 10, 15, 20 and 30 scans,
for both datasets) are shared with the agreement of the supervising lab. With them, the test scores of
`results/raw` can be recomputed without retraining, on an EPFL SCITAS GPU cluster (Izar, or Kuma once Izar
closes). Steps 5 and 6 were tested on Izar with the shared checkpoints.

**Expected layout** (from the repository root):

    checkpoints/<dataset>/<run>/best.pt        # feta|bobs ; A_full B_full C_full D_full A_5 ... A_30 D_5 ... D_30
    data/nnUNet_preprocessed/Dataset101_FeTA/  # ptPlans__SSL3D_FeTA____*.json and SSL3D_test/ (16 cases x 3 files)
    data/nnUNet_preprocessed/Dataset102_BOBs/  # ptPlans__SSL3D_BOBs____*.json and SSL3D_test/ (14 sessions x 3 files)
    $HOME/containers/ssl3d_nnunet.sif          # the project's container

**Step 1 — code.** On the cluster:

    git clone https://github.com/Yasmine-bou/-brain-mri-foundation-models.git brain-mri-foundation-models
    cd brain-mri-foundation-models
    mkdir -p logs

**Step 2 — container** (once). It contains nnU-Net, PyTorch, CUDA and the SSL3D encoder used by C and D:

    mkdir -p $HOME/containers
    apptainer build $HOME/containers/ssl3d_nnunet.sif docker://petermcgor/nnunetv2:1.1.0-nnssl

**Step 3 — data.** FeTA and BOBs cannot be redistributed publicly. With the agreement of the
supervising lab, the course staff can access them in this
[restricted Google Drive folder](https://drive.google.com/drive/folders/1XLhVmBSaFQhwrq-jDrHktd1LpNMKo-J5?usp=sharing)
(request access with your EPFL address). Anyone else should request the data as described in
[data/README.md](data/README.md). Place the downloaded folders in `data/` of your local copy
(ignored by git):

    data/FeTA/feta_2.4/                                  ← feta_2.4 in Drive
    data/bobs/resampled75/                               ← resampled75 in Drive
    data/bobs/neonatal_bobsV1.0/phenotype/sessions.tsv   ← sessions.tsv in Drive

Preprocessing uses Docker, so run it on a computer with Docker (no GPU needed, section 4 of the
[guide](REPRODUCIBILITY_GUIDE.md)), then copy the result to the cluster:

    python -m scripts.run_pipeline prepare --dataset all     # on the computer with Docker
    rsync -av data/nnUNet_preprocessed/ <user>@izar.hpc.epfl.ch:~/brain-mri-foundation-models/data/nnUNet_preprocessed/

Only `SSL3D_test/` and the `ptPlans__*.json` file of each dataset are needed for evaluation. Check on the cluster:

    ls data/nnUNet_preprocessed/Dataset101_FeTA/SSL3D_test | wc -l   # 48
    ls data/nnUNet_preprocessed/Dataset102_BOBs/SSL3D_test | wc -l   # 42

**Step 4 — checkpoints.** Download
[checkpoints_28_experiments.tar.gz](https://drive.google.com/file/d/1wfNBmUfhNpI03nn43i4JAKRAh_RXwBpu/view?usp=sharing),
copy it to the repository on the cluster (`scp checkpoints_28_experiments.tar.gz <user>@izar.hpc.epfl.ch:~/brain-mri-foundation-models/`)
and extract it:

    tar xzf checkpoints_28_experiments.tar.gz && mv checkpoints_to_share checkpoints
    find checkpoints -name best.pt | wc -l                            # 28

Each `best.pt` holds the weights selected on validation and the run configuration (also in
`results/raw/**/config.json`). `checkpoints/` and `data/` are ignored by git.

**Step 5 — evaluate.** The job checks every input, then evaluates each run on its test split:

    RUNS="A_full B_full C_full D_full" sbatch scripts/training/evaluate_checkpoints.sbatch   # the 8 full-data runs
    sbatch scripts/training/evaluate_checkpoints.sbatch                                       # all 28 (done runs are skipped)
    squeue -u $USER                                   # wait until the job has finished
    tail logs/evaluate_checkpoints_<jobid>.out         # one line per brain, then the mean Dice of each run

On Kuma, also choose a partition and QOS (`sbatch -p l40s --qos=academic ...`). The scores are written to
`outputs/reevaluation/<dataset>/<run>/`.

**Step 6 — compare with the archived scores:**

    python3 scripts/analysis/compare_with_archive.py

Every evaluated run should print `OK` (largest per-case Dice difference below 1e-4), e.g.
`feta  B_full  16 cases  max Dice difference 0.0e+00  OK`.

### 3. Retrain everything

Preprocessing, the training commands of every model and the Slurm wrappers are described in sections 4 and 5
of the [guide](REPRODUCIBILITY_GUIDE.md). Every run's settings are in `results/raw/**/config.json`; after
training, evaluate with steps 5 and 6 above (`CKPT_ROOT=<folder with your runs>`).

## Tests

Without data or GPU (about one minute):

    python -m unittest scripts.tests.test_label_subsets scripts.tests.test_metrics_and_statistics scripts.tests.test_training_smoke

The smoke test trains A, B, C and D for two short epochs on synthetic volumes, with a tiny stand-in for the
nnU-Net network, then resumes and evaluates them: it checks the code paths, not the results. Checks on the real
data and the SSL3D weights are in section 3 of the guide.

## Data splits and model selection

- **Fixed splits, by participant.** FeTA: 48 / 16 / 16 volumes for training / validation / test. BOBs: 42 / 15 / 14 sessions, with all sessions of an infant in the same split. The splits are committed in [data/splits](data/splits) and can be regenerated with `scripts.preprocessing.create_splits`.
- **Model selection on validation.** Every run is validated every 10 epochs, and the checkpoint with the best validation Dice (`best.pt`) is evaluated once on the test set with [scripts/training/evaluate.py](scripts/training/evaluate.py).
- **No k-fold cross-validation.** One training run takes 1.5 to 4.9 GPU-hours, and the study has 28 runs. Instead, the uncertainty of every comparison is estimated on the test set with participant-level bootstrap intervals and exact sign-flip permutation tests, with Holm correction. All runs use seed 0.
- **Hyperparameters.** All models: 100 epochs of 250 iterations, batch size 1, patch edge 128 (FeTA) or 160 (BOBs), AdamW (weight decay 3e-5) with polynomial decay, cross-entropy + soft Dice, gradient clipping at 12, mixed precision. Learning rate 1e-4, except the pretrained encoder of D (1e-5). Every run stores its full configuration in `results/raw/**/config.json`; the label budgets are described in [LABEL_EFFICIENCY.md](LABEL_EFFICIENCY.md).

## External code, models and data

- **SSL3D encoder:** the ResEnc-L checkpoint of team Pep3Crew in the [SSL3D challenge checkpoint collection](https://huggingface.co/MIC-DKFZ/SSL3D-checkpoints) (CC BY 4.0): Gordaliza et al., *From 100,000+ images to winning the first brain MRI foundation model challenges: Sharing lessons and models*, 2026, [arXiv:2601.13166](https://arxiv.org/abs/2601.13166). Pretrained on OpenMind: Wald et al., *An OpenMind for 3D medical vision self-supervised learning*, ICCV 2025, [arXiv:2412.17041](https://arxiv.org/abs/2412.17041).
- **nnU-Net v2** (planning, preprocessing, ResEnc architecture, augmentation through batchgenerators): Isensee et al., *nnU-Net*, Nature Methods 2021, [doi:10.1038/s41592-020-01008-z](https://doi.org/10.1038/s41592-020-01008-z); Isensee et al., *nnU-Net Revisited*, MICCAI 2024, [arXiv:2404.09556](https://arxiv.org/abs/2404.09556). [nnssl](https://github.com/MIC-DKFZ/nnssl) for the adaptation of the pretrained plans ([scripts/docker_fixes/like_nnssl.py](scripts/docker_fixes/like_nnssl.py) is a modified copy).
- **Datasets:** FeTA 2.4 (Payette et al., Scientific Data 2021, [doi:10.1038/s41597-021-00946-3](https://doi.org/10.1038/s41597-021-00946-3)) and Baby Open Brains ([doi:10.1038/s41597-025-05404-y](https://doi.org/10.1038/s41597-025-05404-y)); access in [data/README.md](data/README.md).
- **Score-based geometry** (notebook 09): variance-exploding score SDE of Song et al., ICLR 2021, [arXiv:2011.13456](https://arxiv.org/abs/2011.13456), in [src/analysis/score_geometry.py](src/analysis/score_geometry.py).
- **Python libraries:** PyTorch, NumPy, SciPy, pandas, scikit-learn, Matplotlib, nibabel and Blosc2 (versions in [requirements.txt](requirements.txt)); huggingface_hub inside the Docker image only.

## Data protection

The repository contains no MRI, segmentation or prediction from FeTA or BOBs. It contains only scores, run settings, small trained probes and score models, and encoder feature vectors of a few thousand sampled validation voxels per dataset (`results/latent_geometry/features`), which are not images. `data/` and `outputs/` are ignored by git, and all notebooks are committed without outputs. Keep the data, predictions and checkpoints on authorised storage.

## Team

Yasmine Bouattour, Gwenaëlle Beulque and Florent Guesde. Academic supervision by Prof. Meritxell Bach Cuadra, with guidance from the MIAL team.
