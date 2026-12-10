"""PyTorch dataset of the preprocessed FeTA and BOBs volumes.

Reads the nnU-Net/SSL3D preprocessing outputs: one ``<case>.b2nd`` MRI and one
``<case>_seg.b2nd`` mask of shape (1, D, H, W) per case, with labels -1
(outside the image signal), 0 (background) and 1-7 (tissues). The committed
split files in data/splits, not the folder contents, define which cases belong
to each split.

A sample is a patch (random, foreground-centred or central) or the whole
volume (``patch_size=None``). Volumes smaller than the patch are centred and
padded with 0 in the image and -1 in the mask. Nothing is remapped: the
training code decides how label -1 is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import blosc2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.datasets.subset_manifest import participant_id


def ssl3d_configuration(dataset_root: Path) -> dict:
    """Read the full-resolution configuration used to preprocess the splits."""
    plans = sorted(dataset_root.glob("ptPlans__*.json"))
    if len(plans) != 1:
        raise FileNotFoundError(
            f"Expected one ptPlans__*.json in {dataset_root}, found {plans}"
        )
    return json.loads(plans[0].read_text())["configurations"]["3d_fullres"]


def ssl3d_spacing(dataset_root: Path) -> tuple[float, float, float]:
    """Read the test grid spacing in array-axis order, in millimeters."""
    spacing = tuple(ssl3d_configuration(dataset_root)["spacing"])
    if len(spacing) != 3 or any(not np.isfinite(v) or v <= 0 for v in spacing):
        raise ValueError(f"Invalid SSL3D spacing in {dataset_root}: {spacing}")
    return spacing


DATASET_IDS = {
    "feta": "Dataset101_FeTA",
    "bobs": "Dataset102_BOBs",
}

# Training cases are in nnU-Net's preprocessing folder; validation and test
# cases were preprocessed separately with the same plans.
SPLIT_FOLDERS = {
    "train": "Spacing__1.00_1.00_1.00___Norm__Z",
    "val": "SSL3D_val",
    "test": "SSL3D_test",
}

# -1 = outside the image signal, 0 = background, 1-7 = tissues.
ALLOWED_LABELS = frozenset(range(-1, 8))

# The committed split files, not folder contents, define the experimental splits.
SPLITS_DIR = Path(__file__).resolve().parents[2] / "data" / "splits"
EXPECTED_CASES = {
    "feta": {"train": 48, "val": 16, "test": 16},
    "bobs": {"train": 42, "val": 15, "test": 14},
}


class SSL3DDataset(Dataset):
    """Preprocessed MRI volumes and masks of one split of FeTA or BOBs.

    Args:
        preprocessed_root: Folder containing Dataset101_FeTA and Dataset102_BOBs,
            or one of these dataset folders.
        dataset: ``"feta"`` or ``"bobs"``.
        split: ``"train"``, ``"val"`` or ``"test"``.
        patch_size: Cubic edge or (D, H, W) of the patches; None for whole volumes.
        sampling: ``"random"`` crop, ``"foreground"`` (centred on a random
            foreground voxel with probability ``foreground_probability``, random
            crop otherwise) or ``"center"``. Default: random for training,
            center otherwise. Whole volumes require ``"center"``.
        foreground_probability: See ``sampling``.
        validate_labels: Check that masks only contain the labels -1 to 7.

    A sample is a dict with ``image`` (float32, (1, D, H, W)), ``mask``
    (int64, (D, H, W)), ``case_id``, ``dataset`` and ``split``. One index is
    one case: random sampling returns a new patch at every access.
    """

    def __init__(
        self,
        preprocessed_root: str | Path,
        dataset: Literal["feta", "bobs"],
        split: Literal["train", "val", "test"],
        patch_size: int | tuple[int, int, int] | None = 160,
        sampling: Literal["random", "foreground", "center"] | None = None,
        foreground_probability: float = 0.5,
        validate_labels: bool = True,
    ) -> None:
        if dataset not in DATASET_IDS:
            raise ValueError(f"Unknown dataset {dataset!r}; choose 'feta' or 'bobs'")

        if split not in SPLIT_FOLDERS:
            raise ValueError(f"Unknown split {split!r}; choose train, val or test")

        if sampling is None:
            sampling = "random" if split == "train" else "center"

        if sampling not in {"random", "foreground", "center"}:
            raise ValueError(f"Unknown sampling strategy: {sampling!r}")

        if not 0.0 <= foreground_probability <= 1.0:
            raise ValueError("foreground_probability must be between 0 and 1")
        if isinstance(patch_size, int):
            patch_size = (patch_size,) * 3

        if patch_size is not None:
            if len(patch_size) != 3 or any(
                not isinstance(s, int) or s <= 0 for s in patch_size
            ):
                raise ValueError("patch_size must be a positive int, 3-tuple, or None")

        if patch_size is None and sampling != "center":
            raise ValueError("When patch_size=None, use sampling='center'")
        # The root may be the preprocessing folder or the dataset folder itself.
        root = Path(preprocessed_root)
        dataset_root = (
            root if root.name == DATASET_IDS[dataset] else root / DATASET_IDS[dataset]
        )

        self.folder = dataset_root / SPLIT_FOLDERS[split]
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Preprocessed split folder missing: {self.folder}")
        # Sorted, so that the dataset index order is reproducible.
        self.images = sorted(
            p for p in self.folder.glob("*.b2nd") if not p.name.endswith("_seg.b2nd")
        )

        if not self.images:
            raise FileNotFoundError(f"No MRI .b2nd files found in {self.folder}")

        masks = {p.name[: -len("_seg.b2nd")] for p in self.folder.glob("*_seg.b2nd")}
        images = {p.name[: -len(".b2nd")] for p in self.images}
        if images != masks:
            raise ValueError(
                f"MRI/mask case IDs differ: "
                f"missing masks={sorted(images - masks)}, "
                f"orphan masks={sorted(masks - images)}"
            )
        # Keep only the cases of the official split (by FeTA subject or BOBs participant).
        split_path = SPLITS_DIR / f"{dataset}_splits.json"
        if not split_path.is_file():
            raise FileNotFoundError(f"Official split file missing: {split_path}")
        splits = json.loads(split_path.read_text(encoding="utf-8"))
        if set(splits) != {"train", "val", "test"}:
            raise ValueError(f"Expected train/val/test keys in {split_path}")
        for name, ids in splits.items():
            if not isinstance(ids, list) or any(not isinstance(i, str) for i in ids):
                raise ValueError(f"Invalid {name} IDs in {split_path}")
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate IDs in {name} of {split_path}")
        if (
            set(splits["train"]) & set(splits["val"])
            or set(splits["train"]) & set(splits["test"])
            or set(splits["val"]) & set(splits["test"])
        ):
            raise ValueError(f"Overlapping official splits: {split_path}")

        expected_ids = set(splits[split])
        if dataset == "feta":

            def case_id_to_subject(case_id):
                return case_id
        else:
            case_id_to_subject = participant_id

        # A folder may hold extra cases from an older run: they must never be used.
        self.images = [
            path
            for path in self.images
            if case_id_to_subject(path.name.removesuffix(".b2nd")) in expected_ids
        ]
        present_ids = {
            case_id_to_subject(path.name.removesuffix(".b2nd")) for path in self.images
        }
        missing = expected_ids - present_ids
        if missing:
            raise ValueError(
                f"{dataset}/{split}: missing official subjects/participants: {sorted(missing)}"
            )
        if len(self.images) != EXPECTED_CASES[dataset][split]:
            raise ValueError(
                f"{dataset}/{split}: expected {EXPECTED_CASES[dataset][split]} MRI cases, "
                f"found {len(self.images)} after split filtering"
            )
        self.dataset_name = dataset
        self.split = split
        self.patch_size = patch_size
        self.sampling = sampling
        self.foreground_probability = foreground_probability
        self.validate_labels = validate_labels

    def __len__(self) -> int:
        return len(self.images)

    @staticmethod
    def _load(path: Path) -> np.ndarray:
        """Read a whole .b2nd array (read-only)."""
        return np.asarray(blosc2.open(str(path), mode="r")[:])

    def _extract_patch(
        self,
        image: np.ndarray,
        mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Crop the same (1, *patch_size) window from the image and the mask.

        Axes smaller than the patch are centred and padded (image 0, mask -1).
        Random choices use the torch RNG, so DataLoader worker seeds apply.
        """
        if self.patch_size is None:
            return image, mask

        spatial_shape = image.shape[1:]
        patch_shape = self.patch_size

        point = None
        if (
            self.sampling == "foreground"
            and torch.rand(1).item() < self.foreground_probability
        ):
            locations = np.argwhere(mask[0] > 0)
            if len(locations) > 0:  # otherwise fall back to a random crop
                idx = torch.randint(len(locations), (1,)).item()
                point = locations[idx]

        # Source window in the volume and destination window in the patch, per axis.
        src_slices = []
        dst_slices = []
        for axis, (dim, target) in enumerate(zip(spatial_shape, patch_shape)):
            if point is not None:
                start = int(point[axis]) - target // 2
                start = max(0, min(start, dim - target))
            elif self.sampling == "center":
                start = max(0, (dim - target) // 2)
            else:
                start = (
                    torch.randint(0, dim - target + 1, (1,)).item()
                    if dim > target
                    else 0
                )
            length = min(dim, target)
            dst_start = (target - dim) // 2 if dim < target else 0
            src_slices.append(slice(start, start + length))
            dst_slices.append(slice(dst_start, dst_start + length))

        img_patch = np.zeros((1, *patch_shape), dtype=np.float32)
        seg_patch = np.full((1, *patch_shape), -1, dtype=np.int64)
        src = (slice(None), *src_slices)
        dst = (slice(None), *dst_slices)
        img_patch[dst] = image[src]
        seg_patch[dst] = mask[src]
        return img_patch, seg_patch

    def __getitem__(self, index: int) -> dict:
        """Load and check one case, then crop it."""
        path = self.images[index]
        case_id = path.name[: -len(".b2nd")]
        image = self._load(path)
        mask = self._load(self.folder / f"{case_id}_seg.b2nd")

        if image.ndim != 4 or image.shape[0] != 1:
            raise ValueError(f"{case_id}: unexpected image shape {image.shape}")
        if mask.shape != image.shape:
            raise ValueError(
                f"{case_id}: image/mask shapes differ: {image.shape} vs {mask.shape}"
            )
        if not np.issubdtype(image.dtype, np.number) or not np.isfinite(image).all():
            raise ValueError(
                f"{case_id}: image contains non-numeric or nonfinite values"
            )
        if not np.isfinite(mask).all() or not np.all(mask == np.rint(mask)):
            raise ValueError(
                f"{case_id}: segmentation contains invalid/non-integer values"
            )
        if self.validate_labels and not set(np.unique(mask).tolist()).issubset(
            ALLOWED_LABELS
        ):
            raise ValueError(f"{case_id}: unexpected mask labels {np.unique(mask)}")

        image = image.astype(np.float32, copy=False)
        mask = mask.astype(np.int64, copy=False)
        image, mask = self._extract_patch(image, mask)
        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)),
            "mask": torch.from_numpy(np.ascontiguousarray(mask[0])),
            "case_id": case_id,
            "dataset": self.dataset_name,
            "split": self.split,
        }
