# SSL3D label efficiency with models A and D

Compare a randomly initialized 3D U-Net (A) and a fully fine-tuned SSL3D
ResEncL model (D). The architectures differ, so the comparison measures the
difference between these two training strategies.

## Protocol

- Generate independent FeTA and BOBs manifests for targets 5, 10, 15, 20
  and 30. The existing train loader checks the official training inventory.
  Both models use the same manifest. The validation and test splits stay fixed.
- For BOBs, select complete infant groups. Each step aims for the closest
  attainable session count while retaining the smaller subset. Ties favor
  fewer sessions. Use actual counts in all plots. The manifest records both
  session and infant counts.
- The launchers use the existing trainer defaults for loss, augmentation,
  optimizer and schedule. Each run uses 100 epochs, 250 sampled patches per
  epoch, batch size 1, validation every 10 epochs and overlap 0.5.
  Patch size is 128³ for FeTA and 160³ for BOBs. D starts from the original
  checkpoint inside the container. Seed 0 is the pilot training and subset
  seed. Holding the iteration budget fixed means smaller subsets are sampled
  more often per case. Before adding the full-data points, compare their
  saved settings against these defaults and document any differences.
- The training job evaluates `best.pt` on validation after training. Compare
  the independent validation summary with the best logged validation Dice.
  Run the test evaluation only after the protocol is fixed. Manifest training
  reserves a fresh output directory and rejects resume. Independent evaluation
  rejects existing results for the requested split.

## Push from VS Code

```bash
git switch label-efficiency
git merge --ff-only ed2aaa8
git add .gitattributes LABEL_EFFICIENCY.md scripts/analysis/aggregate_ad_label_efficiency.py scripts/experiments/generate_label_subsets.py scripts/tests/test_label_subsets.py scripts/training/label_efficiency_A.sbatch scripts/training/label_efficiency_D.sbatch scripts/training/run_label_efficiency.sh scripts/training/train_unet.py scripts/training/train_finetune.py src/datasets/ssl3d_dataset.py src/datasets/subset_manifest.py
git commit -m "Add shared A/D label-efficiency experiments"
git push -u origin label-efficiency
```

Commit `ed2aaa8` provides the analysis helpers imported by the aggregator.

## Launch the 10-case FeTA pilot on Kuma

In a shell on Kuma:

```bash
git -C "$HOME/brain-mri-foundation-models-git" fetch origin label-efficiency
git -C "$HOME/brain-mri-foundation-models-git" worktree add --detach "$HOME/brain-mri-label-efficiency" FETCH_HEAD
cd "$HOME/brain-mri-label-efficiency"
export CONTAINER="$HOME/containers/ssl3d_nnunet.sif"
export PREPROCESSED_ROOT="$HOME/brain-mri-foundation-models-git/data/nnUNet_preprocessed"
export LABEL_OUTPUT_ROOT="$HOME/brain-mri-label-efficiency-outputs/label_efficiency"
mkdir -p logs
apptainer exec --bind "$HOME:$HOME" "$CONTAINER" \
    python -m scripts.experiments.generate_label_subsets --dataset feta \
    --preprocessed-root "$PREPROCESSED_ROOT" --out-dir "$LABEL_OUTPUT_ROOT/manifests" --seed 0
sbatch --partition=l40s scripts/training/label_efficiency_A.sbatch feta 10 0
sbatch --partition=l40s scripts/training/label_efficiency_D.sbatch feta 10 0
```

For Izar use `--partition=gpu`. The wrappers request one GPU, eight CPU
cores, and 40 GB of host RAM. Keep the dedicated worktree on the recorded
commit while jobs are queued or running. Outputs live outside the worktree.
For the later BOBs runs, generate manifests with `--dataset bobs` and use
the same launchers with `bobs` in place of `feta`.

## Evaluate and aggregate

After validating the pilot and fixing the protocol, run the following on an
allocated GPU in the same worktree with the same exported paths. Use `val`
instead of `test` if independent validation still needs to run.

```bash
bash scripts/training/run_label_efficiency.sh test A feta 10 0
bash scripts/training/run_label_efficiency.sh test D feta 10 0
```

Copy approved small artifacts to local `outputs/label_efficiency/` under
the same dataset/run names. Each run has `config.json`, `metrics.csv`,
`eval_*_summary.json`, and `eval_*_cases.csv`. Save the manifests with the
run artifacts. Keep checkpoints and medical volumes on authorized storage.
Review permissions before sharing case-level files or manifests. New run
directories under `outputs/` are ignored by Git.

```bash
python -m scripts.analysis.aggregate_ad_label_efficiency --out-dir results/ad_pilot A=outputs/label_efficiency/feta/A_10_seed0 D=outputs/label_efficiency/feta/D_10_seed0
```

Add other completed runs, including existing full-data runs, as additional
`A=...` or `D=...` arguments. The command checks test membership, matching
case IDs for paired runs, and the dataset patch size. It writes per-run and
per-class test CSVs, paired Dice differences where available, and a PDF.
Dice SD describes case variability within a run. HD95 gives equal weight
to each class with a finite case mean and tracks NaN and infinite values
separately. The PDF uses one series per training/subset seed and separate
markers for full-data points. Use `--no-plot` for a standard-library-only
CSV export and a fresh output directory on each invocation. Commit reviewed
tables and figures from `results/` as needed.
