"""Verify shared A/D manifests using synthetic case IDs.

Run without PyTorch, MRI data or checkpoints:
    python -m unittest scripts.tests.test_label_subsets
"""

import json
import tempfile
import unittest
from pathlib import Path

from src.datasets.subset_manifest import TARGETS, load_manifest, nested_manifests


class LabelSubsetTests(unittest.TestCase):
    """Cover deterministic selection and rejection of incompatible manifests."""

    def test_feta_nested_exact_and_independent_of_input_order(self):
        cases = [f"sub-{i:03}" for i in range(48)]
        manifests = list(nested_manifests("feta", cases, 0))
        self.assertEqual(manifests, list(nested_manifests("feta", cases[::-1], 0)))
        self.assertNotEqual(manifests, list(nested_manifests("feta", cases, 1)))
        previous = set()
        for target, manifest in zip(TARGETS, manifests):
            chosen = set(manifest["case_ids"])
            self.assertEqual(len(chosen), target)
            self.assertTrue(previous < chosen <= set(cases))
            previous = chosen

    def test_bobs_keeps_all_sessions_and_uses_nearest_attainable_size(self):
        cases = [f"sub-{i:03}_ses-{j}" for i in range(21) for j in (1, 2)]
        manifests = list(nested_manifests("bobs", cases, 0))
        self.assertEqual([item["num_cases"] for item in manifests], [4, 10, 14, 20, 30])
        previous = set()
        for manifest in manifests:
            subjects = set(manifest["participant_ids"])
            self.assertTrue(previous < subjects)
            self.assertEqual(
                manifest["case_ids"],
                [case for case in cases if case.split("_")[0] in subjects],
            )
            previous = subjects

    def test_manifest_rejects_foreign_case_and_incomplete_participant(self):
        cases = [f"sub-{i:03}_ses-{j}" for i in range(21) for j in (1, 2)]
        manifest = list(nested_manifests("bobs", cases, 0))[1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "subset.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            _, indices = load_manifest(path, "bobs", cases)
            self.assertEqual([cases[index] for index in indices], manifest["case_ids"])
            for replacement in ([], ["sub-999_ses-1"]):
                modified = {
                    **manifest,
                    "case_ids": replacement + manifest["case_ids"][1:],
                }
                path.write_text(json.dumps(modified), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "manifest differs"):
                    load_manifest(path, "bobs", cases)
