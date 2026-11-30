"""nnU-Net's default training augmentation, reused unchanged.

SSL3D models are fine-tuned with the nnU-Net trainer, so they see
nnU-Net's standard 3D augmentation. To train every model in this project
the same way, we call that exact pipeline
(``nnUNetTrainer.get_training_transforms``) instead of re-implementing it.
It is available inside the nnSSL container (nnunetv2 + batchgeneratorsv2).

With the default 3D settings it applies, per patch:
    spatial: rotation ±30° (p 0.2), scaling 0.7–1.4 (p 0.2)
    Gaussian noise (p 0.1), Gaussian blur (p 0.2)
    brightness ×0.75–1.25 (p 0.15), contrast (p 0.15)
    low-resolution simulation (p 0.25), gamma (p 0.1 inverted, p 0.3)
    mirroring along all three axes
    label -1 -> 0 (background)

The transforms run on the CPU, one sample at a time, inside the DataLoader
workers (as in nnU-Net).
"""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

# nnU-Net's 3D defaults (configure_rotation_dummyDA_mirroring_and_inital_patch_size).
ROTATION_3D = (-30.0 / 360 * 2 * math.pi, 30.0 / 360 * 2 * math.pi)
MIRROR_AXES_3D = (0, 1, 2)


def use_mask_for_norm_from_plans(
    preprocessed_root: Path, dataset_folder: str
) -> list[bool]:
    """Read ``use_mask_for_norm`` of the SSL3D plans (one flag per channel)."""
    plans = sorted((Path(preprocessed_root) / dataset_folder).glob("ptPlans__*.json"))
    if len(plans) != 1:
        raise FileNotFoundError(
            f"Expected one ptPlans__*.json in {dataset_folder}, found {plans}"
        )
    configuration = json.loads(plans[0].read_text())["configurations"]["3d_fullres"]
    return list(configuration["use_mask_for_norm"])


def nnunet_training_transforms(
    patch_size: tuple[int, int, int],
    num_classes: int,
    use_mask_for_norm: list[bool],
):
    """nnU-Net's training augmentation pipeline for 3D patches (no deep supervision)."""
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

    wanted = dict(
        patch_size=tuple(patch_size),
        rotation_for_DA=ROTATION_3D,
        deep_supervision_scales=None,
        mirror_axes=MIRROR_AXES_3D,
        do_dummy_2d_data_aug=False,
        use_mask_for_norm=use_mask_for_norm,
        is_cascaded=False,
        foreground_labels=list(range(1, num_classes)),
        regions=None,
        ignore_label=None,
    )
    # Fail loudly if the installed nnU-Net expects arguments we do not set.
    parameters = inspect.signature(nnUNetTrainer.get_training_transforms).parameters
    missing = [
        name
        for name, p in parameters.items()
        if p.default is inspect.Parameter.empty and name not in wanted
    ]
    if missing:
        raise RuntimeError(
            f"Unsupported nnU-Net version: get_training_transforms needs {missing}"
        )
    return nnUNetTrainer.get_training_transforms(
        **{name: value for name, value in wanted.items() if name in parameters}
    )


class NnUNetAugmentedDataset(Dataset):
    """Applies nnU-Net's training transforms to the samples of another dataset.

    The wrapped dataset must return ``{"image": (1, D, H, W) float,
    "mask": (D, H, W) int, ...}`` (as SSL3DDataset does). The returned sample
    has the same keys and shapes, with the augmented image and mask; the
    mask no longer contains -1.
    """

    def __init__(self, dataset: Dataset, transforms) -> None:
        self.dataset = dataset
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict:
        sample = dict(self.dataset[index])
        out = self.transforms(
            image=torch.as_tensor(sample["image"]).float(),
            segmentation=torch.as_tensor(sample["mask"])[None].to(torch.int16),
        )
        sample["image"] = out["image"].float()
        sample["mask"] = out["segmentation"][0].long()
        return sample


def seed_worker(worker_id: int) -> None:
    """DataLoader worker init: distinct NumPy seeds, one thread per worker (as nnU-Net)."""
    np.random.seed(torch.initial_seed() % 2**32)
    torch.set_num_threads(1)
