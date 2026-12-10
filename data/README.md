# Datasets

The study uses one T2-weighted image and one seven-class foreground segmentation per scan. The repository includes the fixed [FeTA](splits/feta_splits.json) and [BOBs](splits/bobs_splits.json) split definitions. Place imaging data and metadata locally under data/ using the layout below.

| Dataset | Local inputs | Train / validation / test |
|---|---|---|
| [FeTA 2.4](https://fetachallenge.github.io/pages/Data_download.html) | FeTA/feta_2.4/ with sub-*/anat/ and participants.tsv | 48 / 16 / 16 volumes |
| [Baby Open Brains](https://doi.org/10.1038/s41597-025-05404-y) | bobs/resampled75/ with the project T2w and derived BOBs9 masks; bobs/neonatal_bobsV1.0/phenotype/sessions.tsv for subgroup analysis | 42 / 15 / 14 sessions |

Request FeTA through its data-access process. Obtain the original BOBs release through the paper's data-record links and obtain the project's resampled75 derivative from the project team or data provider. The public original FreeSurfer-style masks and lookup do not substitute for the derived BOBs9 masks used here. The verified numeric remapping and FeTA class definitions are in [labels.json](../configs/labels.json).

## Label conventions

The BOBs9 masks follow the dHCP DrawEM9 tissue convention. The masks contain the codes 0, 2, 3, 5, 6, 7, 8 and 9. We map them to the classes 0–7 as follows:

| Class | FeTA | BOBs (BOBs9 code) |
|---|---|---|
| 0 | background | outside the head (0) |
| 1 | external CSF | cortical grey matter (2) |
| 2 | grey matter | white matter (3) |
| 3 | white matter | ventricles (5) |
| 4 | ventricles | cerebellum (6) |
| 5 | cerebellum | deep grey matter (7) |
| 6 | deep grey matter | brainstem (8) |
| 7 | brainstem | hippocampus and amygdala (9) |

The masks never contain DrawEM9 codes 1 (CSF) or 4 (non-brain tissue inside the head). BOBs therefore has no CSF class. We checked the mapping on 10 masks: the tissue volumes and positions match the anatomy, with the cerebellum lowest and cortical grey matter largest.

The same class index means a different tissue in each dataset. Per-class results can only be compared by tissue name, never by index. Merging the two datasets would first require a common label map.

The converters produce Dataset101_FeTA and Dataset102_BOBs under nnUNet_raw/. The preprocessing stage builds their training, validation and test directories under nnUNet_preprocessed/. The [reproducibility guide](../REPRODUCIBILITY_GUIDE.md) documents the commands. Keep MRI data, prediction masks and checkpoints on authorized storage.
