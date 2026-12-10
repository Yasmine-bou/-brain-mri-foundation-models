"""CPU smoke test of the training and evaluation code of models A-D, without MRI data.

nnU-Net is replaced by a tiny stand-in network and an identity augmentation,
and every case of the committed splits is a small synthetic volume. Each
trainer runs one short epoch, then scripts/training/evaluate.py scores the
test split. This checks the code paths (data loading, checkpoints, resume,
evaluation), not the results. Takes about a minute:

    python -m unittest scripts.tests.test_training_smoke
"""

import csv
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import blosc2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
CHANNELS = (32, 64, 128, 256, 320, 320)  # ResEncL stage widths, used by model A


class StubEncoder(nn.Module):
    """Six strided stages with the ResEncL widths ("stem" and "stages", as ResEncL)."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv3d(1, 4, 3, padding=1)
        widths = (4, *CHANNELS)
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.Conv3d(
                    widths[i], widths[i + 1], 3, stride=1 if i == 0 else 2, padding=1
                ),
                nn.ReLU(),
            )
            for i in range(len(CHANNELS))
        )

    def forward(self, x):
        x, features = self.stem(x), []
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features


class StubDecoder(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.heads = nn.ModuleList(nn.Conv3d(c, num_classes, 1) for c in CHANNELS)

    def forward(self, skips):
        size = skips[0].shape[2:]
        return sum(
            F.interpolate(head(s), size=size, mode="trilinear", align_corners=False)
            for head, s in zip(self.heads, skips)
        )


def get_network_from_name(arch_class_name, input_channels, output_channels, **_):
    network = types.SimpleNamespace(
        encoder=StubEncoder(), decoder=StubDecoder(output_channels)
    )
    network.decoder.encoder = network.encoder
    return network


class StubTrainer:
    @staticmethod
    def get_training_transforms(
        patch_size,
        rotation_for_DA,
        deep_supervision_scales,
        mirror_axes,
        do_dummy_2d_data_aug,
        use_mask_for_norm=None,
        is_cascaded=False,
        foreground_labels=None,
        regions=None,
        ignore_label=None,
    ):
        return lambda image, segmentation: {
            "image": image,
            "segmentation": segmentation.clamp(min=0),
        }


def install_stub_nnunet():
    modules = {
        "nnunetv2": types.ModuleType("nnunetv2"),
        "nnunetv2.utilities": types.ModuleType("nnunetv2.utilities"),
        "nnunetv2.utilities.get_network_via_name": types.ModuleType("x"),
        "nnunetv2.training": types.ModuleType("nnunetv2.training"),
        "nnunetv2.training.nnUNetTrainer": types.ModuleType(
            "nnunetv2.training.nnUNetTrainer"
        ),
        "nnunetv2.training.nnUNetTrainer.nnUNetTrainer": types.ModuleType("y"),
    }
    modules[
        "nnunetv2.utilities.get_network_via_name"
    ].get_network_from_name = get_network_from_name
    modules["nnunetv2.training.nnUNetTrainer.nnUNetTrainer"].nnUNetTrainer = StubTrainer
    sys.modules.update(modules)


def write_synthetic_data(root: Path) -> None:
    """One small random volume per case of the committed splits, in the preprocessed layout."""
    rng = np.random.default_rng(0)
    folders = {
        "train": "Spacing__1.00_1.00_1.00___Norm__Z",
        "val": "SSL3D_val",
        "test": "SSL3D_test",
    }
    counts = {"feta": (48, 16, 16), "bobs": (42, 15, 14)}
    for dataset, name in (("feta", "Dataset101_FeTA"), ("bobs", "Dataset102_BOBs")):
        splits = json.loads(
            (ROOT / "data/splits" / f"{dataset}_splits.json").read_text()
        )
        plans = {
            "configurations": {
                "3d_fullres": {"spacing": [1, 1, 1], "use_mask_for_norm": [False]}
            }
        }
        (root / name).mkdir(parents=True)
        (root / name / "ptPlans__stub.json").write_text(json.dumps(plans))
        for (split, ids), count in zip(splits.items(), counts[dataset]):
            cases = list(ids)
            if dataset == "bobs":  # session-level cases; some infants have two sessions
                cases = [f"{p}_ses-1" for p in ids] + [f"{p}_ses-2" for p in ids]
                cases = cases[:count]
            folder = root / name / folders[split]
            folder.mkdir()
            for case in cases:
                image = rng.normal(size=(1, 20, 22, 18)).astype(np.float32)
                mask = np.zeros(image.shape, np.int8)
                mask[0, 4:16, 4:18, 3:15] = rng.integers(0, 8, size=(12, 14, 12))
                mask[0, :1] = -1
                blosc2.asarray(image, urlpath=str(folder / f"{case}.b2nd"), mode="w")
                blosc2.asarray(mask, urlpath=str(folder / f"{case}_seg.b2nd"), mode="w")


class TrainingSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        install_stub_nnunet()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        write_synthetic_data(cls.root / "data")
        torch.manual_seed(1)
        ssl3d = get_network_from_name("ResEncL", 1, 8).encoder.state_dict()
        cls.ssl3d = cls.root / "ssl3d.pth"
        torch.save(
            {"network_weights": {f"encoder.{k}": v for k, v in ssl3d.items()}},
            cls.ssl3d,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def common(self, run):
        return [
            "--preprocessed-root", str(self.root / "data"), "--dataset", "bobs",
            "--patch-size", "64", "--epochs", "2", "--iterations-per-epoch", "2",
            "--val-every", "1", "--num-workers", "0", "--device", "cpu",
            "--output-dir", str(self.root / "runs"), "--run-name", run,
        ]  # fmt: skip

    def evaluate(self, run, *extra, name=None):
        from scripts.training import evaluate

        out = self.root / "eval" / (name or run)
        evaluate.main(
            ["--run-dir", str(self.root / "runs" / run), "--out-dir", str(out), *extra]
        )
        return out

    def test_models_train_resume_and_evaluate(self):
        from scripts.training import train_finetune, train_frozen_decoder, train_unet

        train_unet.main(self.common("A"))
        train_frozen_decoder.main(
            [*self.common("B"), "--encoder", "random", "--skip-final-eval"]
        )
        train_frozen_decoder.main(
            [
                *self.common("C"),
                "--encoder",
                "pretrained",
                "--checkpoint",
                str(self.ssl3d),
            ]
        )
        train_finetune.main([*self.common("D"), "--checkpoint", str(self.ssl3d)])

        for run in "ABCD":
            folder = self.root / "runs" / run
            with (folder / "metrics.csv").open() as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 2)
            out = self.evaluate(run, "--save-predictions")
            summary = json.loads((out / "eval_test_summary.json").read_text())
            self.assertEqual(summary["model"], run)
            self.assertEqual(summary["num_cases"], 14)
            self.assertIn("hd95_1", summary)
            self.assertEqual(len(list((out / "predictions_test").glob("*.npz"))), 14)
        self.assertTrue((self.root / "runs/C/results.json").is_file())

        # Resuming a finished run trains no further epoch; a changed setting is refused.
        train_unet.main([*self.common("A"), "--resume"])
        with self.assertRaises(RuntimeError):
            train_unet.main([*self.common("A"), "--resume", "--seed", "1"])
        with self.assertRaises(FileExistsError):
            train_unet.main(self.common("A"))

        # Exporting one case writes its mask and no metrics.
        out = self.evaluate("B", "--case-id", "sub-198202_ses-1", name="B_case")
        self.assertEqual(
            [p.name for p in (out / "predictions_test").iterdir()],
            ["sub-198202_ses-1.npz"],
        )
        self.assertFalse((out / "eval_test_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
