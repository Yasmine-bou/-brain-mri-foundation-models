# Label-efficiency protocol

Models A and D use the same fixed test and validation cohorts and the same seed-0 training subset at each label budget. A trains a plain encoder and ResEncL decoder from scratch. D fine-tunes the SSL3D encoder and trains a ResEncL decoder. The contrast compares these two complete pipelines.

The budgets are 5, 10, 15, 20 and 30 scans, plus 48 FeTA volumes or 42 BOBs sessions for full data. FeTA subsets are nested. BOBs subsets retain complete participant groups and choose the closest attainable session count at each step while retaining earlier selections. Plots use the realized counts. The manifests ([results/raw/manifests](results/raw/manifests)) and the run configurations record the training IDs.

All runs use 100 epochs, 250 iterations per epoch, batch size one, validation every 10 epochs and 50% sliding-window overlap. Patch edges are 128 voxels for FeTA and 160 for BOBs. A constant iteration budget gives each scan more opportunities to be sampled at smaller budgets. The study uses one seed for training and subset selection.

See the [reproduction guide](REPRODUCIBILITY_GUIDE.md) for launching runs and the [final results](results/shared_decoder/RESULTS_SUMMARY.md) for the measured curves.
