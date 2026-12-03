# Datasets

The study uses one T2-weighted image and one seven-class foreground segmentation per scan. The repository includes the fixed [FeTA](splits/feta_splits.json) and [BOBs](splits/bobs_splits.json) split definitions. Place imaging data and metadata locally under data/ using the layout below.

| Dataset | Local inputs | Train / validation / test |
|---|---|---|
| [FeTA 2.4](https://fetachallenge.github.io/pages/Data_download.html) | FeTA/feta_2.4/ with sub-*/anat/ and participants.tsv | 48 / 16 / 16 volumes |
| [Baby Open Brains](https://doi.org/10.1038/s41597-025-05404-y) | bobs/resampled75/ with the project T2w and derived BOBs9 masks; bobs/neonatal_bobsV1.0/phenotype/sessions.tsv for subgroup analysis | 42 / 15 / 14 sessions |

Request FeTA through its data-access process. Obtain the original BOBs release through the paper's data-record links and obtain the project's resampled75 derivative from the project team or data provider. The public original FreeSurfer-style masks and lookup do not substitute for the derived BOBs9 masks used here. The verified numeric remapping and FeTA class definitions are in [labels.json](../configs/labels.json).

The converters produce Dataset101_FeTA and Dataset102_BOBs under nnUNet_raw/. The preprocessing stage builds their training, validation and test directories under nnUNet_preprocessed/. The [reproducibility guide](../REPRODUCIBILITY_GUIDE.md) documents the commands. Keep MRI data, prediction masks and checkpoints on authorized storage.
