# Reproducing the experiments

## 1. Rebuild tables and figures from archived scores

Run from the repository root with Python 3.11.

    python -m pip install -r requirements.txt
    python scripts/analysis/generate_final_results.py
    python scripts/analysis/generate_supplementary_results.py

The final 28 runs use results/raw/new_model_A for A and results/raw/full_data and results/raw/label_efficiency for B/C/D. The analysis checks test membership and matching A/D training IDs before producing the supplementary outputs. The old A artifacts remain available through --legacy-model-a. Use --out-root to generate an independent copy. The main generator also supports --no-plot.

The subgroup figure, subgroup CSV and FeTA patch geometry are included from the local-data run. To recompute them, place the data as described in the [data guide](data/README.md), install Blosc2, then run:

    python scripts/analysis/generate_supplementary_results.py --with-local-data

For the Overleaf manuscript, import the required figure PDFs from results/shared_decoder/figures. The CSV tables in results/shared_decoder/tables contain the values used in the figures and comparisons.

For custom runs, use the following commands to inspect one run or compare a matching A/D pair:

    python -m scripts.analysis.analyze_runs results/raw/new_model_A/feta/A_full_seed0
    python -m scripts.analysis.aggregate_ad_label_efficiency --out-dir results/custom_ad A=results/raw/new_model_A/feta/A_5_seed0 D=results/raw/label_efficiency/feta/D_5_seed0

## 2. Prepare the data

Install the [host and notebook dependencies](requirements.txt), start Docker, and obtain the files in the [data guide](data/README.md). Preprocessing uses petermcgor/nnunetv2:1.1.0-nnssl. The checkpoint identifier used by the runs is BaseMAETrainerExtendedHealth__nnsslPlans__onemmiso/fold_all/checkpoint_best.pth under /opt/nnunet_resources/models/. Use the project checkpoint from the original container or the project team. Record the image ID and checkpoint SHA-256 when rerunning from a new environment.

    python -m scripts.run_pipeline prepare --dataset all --bobs-dir data/bobs/resampled75
    python -m scripts.run_pipeline validate --dataset all
    python -m scripts.run_pipeline test

The pipeline converts raw images, prepares plans from training scans, adapts the SSL3D plans, preprocesses validation and test data using those plans, and validates the outputs. To inspect commands without starting containers, add --dry-run.

On reruns, prepare reuses complete outputs and stops if it finds partial or
inconsistent training files. Validate mounts the data read-only and inspects
all cases. Test is a separate CPU smoke check that reads one batch per split.

The [validation scripts](scripts/validation) inspect every preprocessed scan and
mask, verify the plans, and check split membership and metadata. FeTA is checked
against the archived subject lists. BOBs is checked against the raw nnU-Net
inventory, with repeated sessions kept within one participant split. Run
them through scripts.run_pipeline validate or use their --help commands to
provide paths outside Docker. Use metadata from trusted preprocessing outputs.

The preprocessing notebooks also generate optional visual checks. The
[visualization scripts](scripts/visualization) display three orthogonal MRI
slices and their reference-mask overlays. With local preprocessed data and the
host dependencies installed, run:

    python -m scripts.visualization.visualize_feta_preprocessing --input-dir data/nnUNet_preprocessed/Dataset101_FeTA --splits data/splits/feta_splits.json --output-dir outputs/qa_feta
    python -m scripts.visualization.visualize_bobs_preprocessing --input-dir data/nnUNet_preprocessed/Dataset102_BOBs --output-dir outputs/qa_bobs

Keep these dataset-derived PNGs local. The model prediction figures are
generated separately by the qualitative analysis workflow below.

The files in [scripts/preprocessing](scripts/preprocessing) separate three stages.
The FeTA and BOBs converters write the nnU-Net raw layout with the archived splits.
The split generator reproduces the participant assignments from the dataset
metadata. The two validation/test scripts apply the plans fitted on training data.

The normal pipeline reads the archived splits. To reproduce them independently,
write the regenerated files to a separate directory and compare them:

    python -m scripts.preprocessing.create_splits --dataset feta --out-dir outputs/split_check
    python -m scripts.preprocessing.create_splits --dataset bobs --out-dir outputs/split_check

The BOBs split command uses the participants.csv supplied with the project's
resampled75 derivative.

To validate all raw MRI and mask pairs before conversion, run:

    python -m scripts.preprocessing.convert_feta_to_nnunet --dry-run
    python -m scripts.preprocessing.convert_bobs_to_nnunet --dry-run

When creating SSL3D plans, the pipeline mounts [like_nnssl.py](scripts/docker_fixes/like_nnssl.py)
read-only over the planning module in the Docker image. This compatibility copy
loads the pretrained checkpoint on CPU. The mount is needed for preprocessing
from scratch with the project's image.

## 3. Train and evaluate

Use the matching nnSSL environment with PyTorch, CUDA and a GPU. On an Apptainer cluster, create a SIF from the project image and run the Python commands inside it with the repository, data and output folders mounted. Use --patch-size 128 for FeTA and --patch-size 160 for BOBs. The archived config.json for each run gives its settings and source commit. Match that config for comparisons to the archived scores.

The following are full-data FeTA examples from inside the container. SSL3D_CHECKPOINT points to the original checkpoint in that environment.

    DATA=data/nnUNet_preprocessed
    RUNS=outputs/reproduction
    python -m scripts.training.train_unet --dataset feta --preprocessed-root "$DATA" --patch-size 128 --decoder resencl --seed 0 --num-workers 8 --output-dir "$RUNS" --run-name A
    python -m scripts.training.train_frozen_decoder --dataset feta --preprocessed-root "$DATA" --patch-size 128 --encoder random --seed 0 --output-dir "$RUNS" --run-name B --skip-final-eval
    python -m scripts.training.train_frozen_decoder --dataset feta --preprocessed-root "$DATA" --patch-size 128 --encoder pretrained --checkpoint "$SSL3D_CHECKPOINT" --seed 0 --output-dir "$RUNS" --run-name C --skip-final-eval
    python -m scripts.training.train_finetune --dataset feta --preprocessed-root "$DATA" --patch-size 128 --checkpoint "$SSL3D_CHECKPOINT" --seed 0 --output-dir "$RUNS" --run-name D

After selecting best.pt by validation Dice, evaluate the full test split:

    python -m scripts.training.evaluate_unet --run-dir "$RUNS/A" --split test --preprocessed-root "$DATA"
    python -m scripts.training.export_frozen_predictions --checkpoint "$RUNS/B/best.pt" --preprocessed-root "$DATA" --out-dir "$RUNS/B"
    python -m scripts.training.export_frozen_predictions --checkpoint "$RUNS/C/best.pt" --pretrained-encoder "$SSL3D_CHECKPOINT" --preprocessed-root "$DATA" --out-dir "$RUNS/C"
    python -m scripts.training.evaluate_finetune --run-dir "$RUNS/D" --split test --preprocessed-root "$DATA" --pretrained-encoder "$SSL3D_CHECKPOINT"

For reduced budgets, generate the manifest for the dataset and pass the same --subset-manifest to A and D. The archived manifests are in results/raw/new_model_A/manifests. For example:

    python -m scripts.experiments.generate_label_subsets --dataset feta --preprocessed-root "$DATA" --out-dir "$RUNS/manifests" --seed 0

For Slurm full-data jobs, use train_unet_izar.sbatch for A and
train_frozen_decoder_izar.sbatch for B or C. Both accept CONTAINER,
PREPROCESSED_ROOT and RUN_NAME. Set OUTPUT_ROOT for a custom Model A output
location. Pass the dataset and patch size explicitly when switching cohorts.
Use the Python command above for full-data D.

For reduced-data Slurm jobs, label_efficiency_A.sbatch and
label_efficiency_D.sbatch take the dataset, target scan count and seed. Both
call run_label_efficiency.sh, which trains from the matching manifest and then
evaluates validation. Set CONTAINER, PREPROCESSED_ROOT and LABEL_OUTPUT_ROOT.
Set SSL3D_CHECKPOINT when the initializer is at a custom path. Create logs/
and place the manifests in LABEL_OUTPUT_ROOT/manifests before submitting.

    mkdir -p logs
    sbatch scripts/training/label_efficiency_A.sbatch feta 5 0
    sbatch scripts/training/label_efficiency_D.sbatch feta 5 0

After validation, run the held-out evaluation on a GPU node with the same paths:

    bash scripts/training/run_label_efficiency.sh test A feta 5 0
    bash scripts/training/run_label_efficiency.sh test D feta 5 0

## 4. Reproduce qualitative figures with saved predictions

The selected IDs are listed in [qualitative_selection.csv](results/shared_decoder/tables/qualitative_selection.csv). The archive contains the scores and configurations. Request prediction files or the original best.pt checkpoints from the project team if you need the matching masks.

A and D export predictions by adding --save-predictions to their evaluation commands. Use copies of the original run directories for reevaluation. For B and C, call export_frozen_predictions with --case-id once per selected case and the corresponding --out-dir. Arrange the archives as <dataset>/<model>/<case_id>.npz under an ignored local folder such as outputs/qualitative_predictions.

    python scripts/analysis/visualize_segmentations.py --prediction-root outputs/qualitative_predictions

The renderer checks all seven per-class Dice values against the archived scores before including a mask. Keep derived masks and any restricted figures on authorized storage.

## 5. Exploratory notebooks

The data inspection, splitting and preprocessing notebooks require the corresponding local datasets. The [final results notebook](notebooks/07_shared_decoder_results.ipynb) reads the archived tables and figures. It runs without MRI data, checkpoints or local training outputs.

## 6. Run the checks

From the repository root, run the fast manifest tests without data or PyTorch:

    python -m unittest scripts.tests.test_label_subsets

With preprocessed FeTA and BOBs data, check patch loading on CPU in the project Docker environment:

    python -m scripts.run_pipeline test

Inside the nnSSL environment with the original checkpoint, first check the
encoder with synthetic input. Then run the same encoder checks on one real
validation patch per dataset on a CUDA node. Set SSL3D_CHECKPOINT to the
initializer path inside that environment.

    python -m scripts.tests.test_frozen_encoder --checkpoint "$SSL3D_CHECKPOINT"
    python -m scripts.tests.test_ssl3d_integration --checkpoint "$SSL3D_CHECKPOINT"
