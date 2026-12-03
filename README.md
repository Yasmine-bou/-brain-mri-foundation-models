# Evaluating the Benefits and Limits of Brain Foundation Models in Developmental MRI

EPFL CS-433 ML4Science · Fall 2026 · Medical Image Analysis Lab (MIAL), UNIL / CHUV

We evaluate whether self-supervised 3D MRI features improve fetal and infant brain segmentation, how much full fine-tuning adds, and how performance changes with the number of labeled scans. We use T2-weighted MRI from [FeTA](https://doi.org/10.1038/s41597-021-00946-3) and [Baby Open Brains](https://doi.org/10.1038/s41597-025-05404-y).

| Model | Encoder | Trainable components |
|---|---|---|
| A | Random plain convolutional encoder | Encoder and ResEncL decoder |
| B | Random ResEncL encoder | ResEncL decoder |
| C | Pretrained SSL3D ResEncL encoder | ResEncL decoder |
| D | Pretrained SSL3D ResEncL encoder | Encoder and ResEncL decoder |

Model definitions live in [src/models](src/models). [Model A](src/models/plain_encoder_resencl_decoder.py)
uses encoder stages from [the Classic U-Net](src/models/classic_unet.py).
[Models B and C](src/models/frozen_resencl.py) share the architecture and differ in
[encoder initialization](src/models/frozen_resencl_encoder.py).
[Model D](src/models/finetuned_resencl.py) makes both components trainable.

## Results

Mean full-data test Dice and standard deviation across held-out scans.

| Dataset | A | B | C | D |
|---|---:|---:|---:|---:|
| FeTA (16 volumes) | 0.8220 ± 0.0927 | 0.8040 ± 0.0991 | 0.8106 ± 0.0942 | **0.8299 ± 0.0809** |
| BOBs (14 sessions) | 0.8803 ± 0.0110 | 0.8602 ± 0.0145 | 0.8703 ± 0.0124 | **0.8840 ± 0.0115** |

C improves on B by 0.0066 on FeTA and 0.0101 on BOBs. D leads A at every tested label budget. At five labeled scans the gaps are 0.0174 and 0.0095, respectively. These are seed-0 comparisons. The A/D contrast includes differences in encoder architecture, initialization and learning rates.

- [Final results summary](results/shared_decoder/RESULTS_SUMMARY.md), [tables](results/shared_decoder/tables) and [figures](results/shared_decoder/figures)
- [Final results notebook](notebooks/07_shared_decoder_results.ipynb)
- [Reproduction guide](REPRODUCIBILITY_GUIDE.md), [dataset access and layout](data/README.md) and [label-efficiency protocol](LABEL_EFFICIENCY.md)

## Recreate the quantitative results

Use Python 3.11 from the repository root. The archived run configurations and per-case scores are sufficient for these commands.

    python -m pip install -r requirements.txt
    python scripts/analysis/generate_final_results.py
    python scripts/analysis/generate_supplementary_results.py

Both commands write to results/shared_decoder. The historical Classic U-Net baseline is documented under [results/old_A](results/old_A). The guide covers the analyses that require local data and how to run training and evaluation.

The manuscript is prepared in Overleaf. The figures in results/shared_decoder/figures are available as PDF and PNG for inclusion there.

## Team

Yasmine Bouattour, Gwenaëlle Beulque and Florent Guesde. Academic supervision by Prof. Meritxell Bach Cuadra, with guidance from the MIAL team.
