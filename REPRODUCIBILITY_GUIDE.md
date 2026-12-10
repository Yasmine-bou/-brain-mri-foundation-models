# Reproducing the experiments

## 1. Rebuild tables and figures from archived scores

Run from the repository root with Python 3.11 or later.

    python -m pip install -r requirements.txt
    python scripts/analysis/generate_final_results.py
    python scripts/analysis/generate_supplementary_results.py
    python scripts/analysis/analyze_computational_cost.py

The 28 runs are archived in results/raw: `full_data/<dataset>/{A,B,C,D}` and
`label_efficiency/<dataset>/{A,D}_<n>_seed0` for n = 5, 10, 15, 20, 30. Each folder holds the run's
config.json, metrics.csv (one row per epoch) and its test evaluation (eval_test_cases.csv,
eval_test_summary.json). The scripts check test membership and matching A/D training IDs before
writing anything. Use --out-root to generate an independent copy; the main generator also supports --no-plot.

The subgroup figure, subgroup CSV and FeTA patch geometry are included from the local-data run. To recompute them, place the data as described in the [data guide](data/README.md), install Blosc2, then run:

    python scripts/analysis/generate_supplementary_results.py --with-local-data

For the Overleaf manuscript, import the required figure PDFs from results/shared_decoder/figures. The CSV tables in results/shared_decoder/tables contain the values used in the figures and comparisons.

For new runs, use the following commands to inspect one run or compare a matching A/D pair:

    python -m scripts.analysis.analyze_runs results/raw/full_data/feta/A
    python -m scripts.analysis.aggregate_ad_label_efficiency --out-dir outputs/custom_ad A=results/raw/label_efficiency/feta/A_5_seed0 D=results/raw/label_efficiency/feta/D_5_seed0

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

Use the matching nnSSL environment with PyTorch, CUDA and a GPU. On an EPFL SCITAS cluster, create a SIF from
the project image (`apptainer build $HOME/containers/ssl3d_nnunet.sif docker://petermcgor/nnunetv2:1.1.0-nnssl`)
and run the Python commands inside it with the repository, data and output folders mounted. The Slurm jobs
were written for Izar, which SCITAS shuts down at the end of 2026; on Kuma, add a partition and QOS when
submitting (e.g. `sbatch -p l40s --qos=academic ...`).
The patch edge defaults to 128 for FeTA and 160 for BOBs, as in the study. The archived config.json of each
run gives all its settings and source commit.

All four trainers share the loop of [src/training/engine.py](src/training/engine.py) and its options
(`--help`). The following are full-data FeTA examples from inside the container. SSL3D_CHECKPOINT points
to the original checkpoint in that environment.

    DATA=data/nnUNet_preprocessed
    RUNS=outputs/reproduction
    python -m scripts.training.train_unet --dataset feta --preprocessed-root "$DATA" --num-workers 8 --output-dir "$RUNS" --run-name A
    python -m scripts.training.train_frozen_decoder --dataset feta --preprocessed-root "$DATA" --encoder random --output-dir "$RUNS" --run-name B --skip-final-eval
    python -m scripts.training.train_frozen_decoder --dataset feta --preprocessed-root "$DATA" --encoder pretrained --checkpoint "$SSL3D_CHECKPOINT" --output-dir "$RUNS" --run-name C --skip-final-eval
    python -m scripts.training.train_finetune --dataset feta --preprocessed-root "$DATA" --checkpoint "$SSL3D_CHECKPOINT" --output-dir "$RUNS" --run-name D

A run interrupted by the cluster continues with the same command and `--resume`. After training,
one evaluator scores the best.pt of any model on the full test split (Dice, VS, HD95, ASSD):

    for model in A B C D; do
        python -m scripts.training.evaluate --run-dir "$RUNS/$model" --split test --preprocessed-root "$DATA" --pretrained-encoder "$SSL3D_CHECKPOINT"
    done

Runs arranged as `<folder>/<dataset>/<run>/best.pt` (`A_full`, ..., `D_30`, like the shared checkpoints)
can be evaluated in one Slurm job and compared with the archived scores:
`CKPT_ROOT=<folder> sbatch scripts/training/evaluate_checkpoints.sbatch`, then
`python3 scripts/analysis/compare_with_archive.py` (README, "Evaluate the trained models").

For reduced budgets, generate the manifests once and pass the same --subset-manifest to A and D. The
archived manifests are in results/raw/manifests; the command below recreates them exactly:

    python -m scripts.experiments.generate_label_subsets --dataset feta --preprocessed-root "$DATA" --out-dir "$RUNS/manifests" --seed 0

For Slurm full-data jobs, use train_unet_izar.sbatch for A and
train_frozen_decoder_izar.sbatch for B or C. Both accept CONTAINER,
PREPROCESSED_ROOT and RUN_NAME. Set OUTPUT_ROOT for a custom Model A output
location, and pass `--dataset bobs` to switch cohorts.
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

The selected IDs are listed in [qualitative_selection.csv](results/shared_decoder/tables/qualitative_selection.csv). The archive contains the scores and configurations; the masks are recomputed from the shared checkpoints (section 2 of "Reproducing the results" in the README) and the test data.

Export the masks with the evaluator: `--case-id` (repeatable) writes only the listed cases, without
metrics, to `<out-dir>/predictions_test/`. Arrange the archives as <dataset>/<model>/<case_id>.npz under an
ignored local folder such as outputs/qualitative_predictions.

    python -m scripts.training.evaluate --run-dir "$RUNS/A" --out-dir outputs/export/feta/A --case-id sub-005

    python scripts/analysis/visualize_segmentations.py --prediction-root outputs/qualitative_predictions

The renderer checks all seven per-class Dice values against the archived scores before including a mask. Keep derived masks and any restricted figures on authorized storage.

## 5. Exploratory notebooks

The data inspection, splitting and preprocessing notebooks require the corresponding local datasets. Notebooks 07–09 are described in section 8.

## 6. Run the checks

From the repository root, run the tests that need neither data nor GPU: label-budget manifests,
metrics and statistics on known cases, and a CPU smoke test that trains, resumes and evaluates A-D on
synthetic volumes with a tiny stand-in for the nnU-Net network (about one minute):

    python -m unittest scripts.tests.test_label_subsets scripts.tests.test_metrics_and_statistics scripts.tests.test_training_smoke

With preprocessed FeTA and BOBs data, check patch loading on CPU in the project Docker environment:

    python -m scripts.run_pipeline test

Inside the nnSSL environment with the original checkpoint, first check the
encoder with synthetic input. Then run the same encoder checks on one real
validation patch per dataset on a CUDA node. Set SSL3D_CHECKPOINT to the
initializer path inside that environment.

    python -m scripts.tests.test_frozen_encoder --checkpoint "$SSL3D_CHECKPOINT"
    python -m scripts.tests.test_ssl3d_integration --checkpoint "$SSL3D_CHECKPOINT"

## 7. Final analyses with the shared decoder

Run from the repository root with the dependencies of [requirements.txt](requirements.txt).
The scripts make the repository importable themselves.

    python scripts/analysis/generate_final_results.py
    python scripts/analysis/generate_supplementary_results.py --with-local-data
    python scripts/analysis/analyze_computational_cost.py

- **Runs.** The full-data contrasts use `results/raw/full_data/<dataset>/{A,B,C,D}`.
- **Paired tests.** The six paired comparisons use every sign permutation over
  participants, with one common sign for all BOBs sessions of the same infant.
  This assumes independent participants and differences that are symmetric
  under the null hypothesis; both follow from the study design and cannot be
  checked from the CSV files alone. The percentile bootstrap draws participants
  20,000 times and keeps all their sessions, to estimate the session-weighted
  mean. The 95 % intervals are per comparison; Holm corrects the six p-values.
  The inference is about the checkpoints of the available seed. A non-significant
  result leaves the difference uncertain; clinical relevance is a separate question.
- **Metrics.** The evaluator (scripts/training/evaluate.py) writes Dice, HD95, VS and
  ASSD to the test files of each run, which the main script reads to build the tables and figures. The
  overall Dice is the mean of the per-case Dice, also used by the tests. For HD95,
  VS and ASSD, the overall value first averages the finite cases per class, then
  the classes with equal weight. VS = `1 - |Vpred - Vref| / (Vpred + Vref)`. A
  class absent from both masks gives NaN; absent from one side only, VS = 0 and an
  infinite distance. ASSD averages the boundary-voxel distances in both
  directions, weighted by the number of boundary voxels. The spacing comes from
  the SSL3D plans after resampling (1 mm). Reference voxels labelled `-1` count as
  background. Summaries written by the current evaluator give the 1-based epoch of
  best.pt as `checkpoint_epoch`; the archived A summaries give it 0-based. Archived evaluations without VS or
  ASSD leave those cells empty. For B and C on BOBs, VS and ASSD were added to the
  existing test files from the archived masks, after checking shape, labels and
  per-class Dice.
- **Rankings and subgroups.** Rankings group the BOBs sessions by infant and list
  only strictly positive gains or strictly negative losses. The subgroups compare
  D−A and are exploratory; `--with-local-data` also writes the individual
  differences by age to `age_differences.csv` (not archived: it lists ages per scan). To add image quality, have the volumes reviewed without
  showing scores or predictions: inspect the three planes with the same contrast
  setting and note blur, noise and artefacts. Use `good` if the boundaries stay
  readable, `limited` if some are hard to follow, `poor` if a whole region has
  boundaries that are hard to see. Record the reader and the reason in a CSV with
  columns `dataset,case_id,quality,reader,reason` and pass it with
  `--quality-csv`; report missing ratings and disagreements.
  `python scripts/analysis/visualize_segmentations.py --quality-review` creates the
  local sheets to review (three central slices per case, intensities shown between
  the 1st and 99th percentiles of the non-zero voxels).
- **Training cost** adds up the archived epoch durations, periodic validation
  included. `--hardware-csv` accepts `dataset,model,gpu,gpu_count,source` with a
  reference to the log or Slurm job. GPU-hours cover the recorded epochs. Compare
  times between models only on the same GPU and under equivalent conditions.

### Export missing masks and time the inference

In the cluster environment, use the original full-data checkpoints and new output
folders. The commands assume the checkpoint and data paths are set.

```bash
for model in A B C D; do
    python -m scripts.training.evaluate --run-dir "$CKPT_ROOT/feta/${model}_full" --preprocessed-root "$DATA" \
        --pretrained-encoder "$SSL3D" --split test --out-dir "$OUT/feta/$model" --save-predictions --benchmark
done
```

Use the same GPU and container for A/B/C/D of one dataset. The timing includes the
sliding window and the transfers of inference, after one warm-up volume. It
excludes data loading, writing the masks and computing the metrics. For each
dataset, put the JSON files under `<timing-root>/<dataset>/<model>/` and pass
`--timing-root` to the cost analysis, which checks the cases and the recorded
conditions before comparing times.

Put the NPZ files under `outputs/predictions/<dataset>/<model>/`, from the
`predictions_test` subfolder of the outputs above. The command below uses the same slice for the
MRI, the reference and the four predictions. `--plane` chooses the axis of the
preprocessed array. To pick cases from the ranking, give a CSV
`dataset,role,case_id` with `--selection`.

```bash
python scripts/analysis/visualize_segmentations.py --prediction-root outputs/predictions
```

Keep the masks and MRI-derived figures on authorised storage. In the report,
distinguish D−A from the isolated effect of pretraining, and treat FeTA and BOBs
as two separate tasks.

## 8. Notebooks 07–09: model comparison, layer probes, latent geometry

Notebooks 08 and 09 and most of notebook 07 run from files committed in `results/`.
The rest reads files in `outputs/`, which is not in the repository (it is derived
from FeTA/BOBs). Re-create it on a GPU cluster with the scripts below, then run the
notebooks locally. The Slurm wrappers are written for EPFL's Izar
(Apptainer container `ssl3d_nnunet.sif` built from the project image); submit
them from the repository root after `mkdir -p logs`. The notebooks are committed
without outputs.

| Notebook | Reads | Produced by |
|---|---|---|
| [07_models_ABCD_story](notebooks/07_models_ABCD_story.ipynb): A/B/C/D on FeTA and BOBs, paired statistics, label efficiency, subgroups, qualitative figures, training cost | `results/raw/` and `results/model_comparison/` (VS/ASSD per brain, archived): enough for sections 1–4 and 7. Sections 5–6 also need `data/nnUNet_preprocessed/`, `data/FeTA/feta_2.4/participants.tsv` and `outputs/predictions/<dataset>/<run>/<case>.npz`, and are skipped without them | [export_test_predictions_izar.sbatch](scripts/analysis/export_test_predictions_izar.sbatch) |
| [08_layer_probes](notebooks/08_layer_probes.ipynb): a linear probe on each encoder stage, random vs SSL3D | `results/layer_probes/<dataset>_probes_{ssl3d,random}/` (archived, so the notebook runs without data; a new run writes to `outputs/layer_probes/`) | [train_layer_probes_izar.sbatch](scripts/training/train_layer_probes_izar.sbatch) |
| [09_latent_geometry](notebooks/09_latent_geometry.ipynb): PCA and score-based local dimension of the stage features | `results/latent_geometry/features/` and `score_models/` (archived, so the notebook runs in under a minute without data); a new export writes to `outputs/stage_features/<dataset>_<encoder>_stage<s>.npz` | [export_stage_features_izar.sbatch](scripts/analysis/export_stage_features_izar.sbatch) |

Commands used for the reported results (seed 0 everywhere):

    # Notebook 07: test predictions of the 28 runs (CKPT_ROOT/<dataset>/<run>/best.pt, see "Evaluate the trained models" in the README)
    CKPT_ROOT=$HOME/checkpoints sbatch scripts/analysis/export_test_predictions_izar.sbatch
    CKPT_ROOT=$HOME/checkpoints RUNS="A_5 A_10 A_15 A_20 A_30 D_5 D_10 D_15 D_20 D_30" \
        sbatch scripts/analysis/export_test_predictions_izar.sbatch

    # Notebook 08: linear probes, 30 epochs x 250 iterations, patch 128 (FeTA) / 160 (BOBs)
    RUN_NAME=feta_probes_ssl3d  sbatch scripts/training/train_layer_probes_izar.sbatch --encoder pretrained
    RUN_NAME=feta_probes_random sbatch scripts/training/train_layer_probes_izar.sbatch --encoder random
    RUN_NAME=bobs_probes_ssl3d  sbatch scripts/training/train_layer_probes_izar.sbatch --encoder pretrained --dataset bobs
    RUN_NAME=bobs_probes_random sbatch scripts/training/train_layer_probes_izar.sbatch --encoder random --dataset bobs

    # Notebook 09: voxel features of the validation brains (pure blocks, 300 points per class and volume)
    sbatch scripts/analysis/export_stage_features_izar.sbatch --stages 2                             # FeTA, purity 0.9
    sbatch scripts/analysis/export_stage_features_izar.sbatch --dataset bobs --stages 2              # BOBs, purity 0.9
    sbatch scripts/analysis/export_stage_features_izar.sbatch --dataset bobs --stages 3 --purity 0.6

The BOBs stage 3 features use purity 0.6: at 0.9, too few 8 mm blocks were kept
for some tissues. Notebook 09 trains one small score model per point
cloud (about 4 minutes each on a laptop CPU or Apple GPU) and caches it in
`outputs/latent_geometry/`; the archived models in `results/latent_geometry/score_models/`
are used when present. Notebook 07 computes VS and ASSD from the predictions
once and caches them in `outputs/analysis/`. The probes and features use only the
training and validation splits; the test set is used only in notebook 07.
