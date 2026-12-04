import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.evaluate_embeddings import (
    far_threshold, identify, make_pairs, negative_pair_count, validate_extraction, main as evaluate_main,
)
from src.evaluate_additional import confidence_intervals, error_analysis, open_set, main as additional_main
from src.defense_report import report
from src.models.arcface import ArcFaceHead
from src.models.recognition import ARCHITECTURES, build_model


def synthetic_data(root):
    names = [f"person{i:02}" for i in range(12)]
    labels = np.repeat(np.arange(12), 6)
    features = np.eye(128, dtype=np.float32)[labels]
    paths = [f"{name}/{i}.jpg" for name in names for i in range(6)]
    rng = np.random.default_rng(44)
    for label in range(2, 12):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if label % 2 == 0:
            features[indices[-1]] = np.eye(128)[(label + 1) % 12]
    return {
        "embeddings": features, "labels": labels, "identities": names, "paths": paths,
        "completed": len(paths), "signature": {"image_root": str(root),
                                                "checkpoint_sha256": "synthetic-checkpoint",
                                                "manifest_sha256": "synthetic-images"},
        "protocol": {"calibration_identities": names[:2], "evaluation_identities": names[2:]},
    }


class RecognitionTests(unittest.TestCase):
    def test_backbones_support_normalized_embeddings_and_training(self):
        torch.set_num_threads(1)
        for architecture in ARCHITECTURES:
            with self.subTest(architecture=architecture):
                torch.manual_seed(42)
                model = build_model(architecture)
                head = ArcFaceHead(128, 3)
                features = model(torch.randn(2, 3, 112, 112))
                self.assertEqual(tuple(features.shape), (2, 128))
                torch.testing.assert_close(features.norm(dim=1), torch.ones(2))
                loss = torch.nn.functional.cross_entropy(head(features, torch.tensor([0, 1])),
                                                         torch.tensor([0, 1]))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0
                                    for p in model.parameters()))
                restored = build_model(architecture)
                restored.load_state_dict(model.state_dict(), strict=True)

    def test_validation_rejects_overlap_duplicate_paths_and_invalid_features(self):
        data = synthetic_data(Path("unused"))
        validate_extraction(data)
        for mutate in (
            lambda d: d["protocol"]["evaluation_identities"].append("person00"),
            lambda d: d["paths"].__setitem__(0, "../escape.jpg"),
            lambda d: d["paths"].__setitem__(0, d["paths"][1]),
            lambda d: d["embeddings"].__setitem__(0, np.zeros(128)),
        ):
            invalid = copy.deepcopy(data)
            mutate(invalid)
            with self.assertRaises(ValueError):
                validate_extraction(invalid)

    def test_unique_pairs_and_tied_threshold(self):
        groups = [np.arange(3), np.arange(3, 6)]
        count = negative_pair_count(groups, 100000)
        self.assertEqual(count, 9)
        pairs, truth = make_pairs(groups, count, 42)
        self.assertEqual(len(set(map(tuple, pairs))), len(pairs))
        self.assertEqual(int(truth.sum()), 6)
        self.assertTrue(np.all(pairs[:, 0] != pairs[:, 1]))
        scores = np.array([.5, .5, .1, 0.])
        self.assertEqual(int((scores >= far_threshold(scores, .25)).sum()), 0)
        for target in (-1, 1):
            with self.assertRaises(ValueError):
                far_threshold(scores, target)

    def test_fresh_cohort_identification_open_set_bootstrap_and_contact_sheets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = synthetic_data(root / "images")
            for path in data["paths"]:
                destination = root / "images" / path
                destination.parent.mkdir(exist_ok=True, parents=True)
                Image.new("RGB", (112, 112), "gray").save(destination)
            metrics, additional = root / "metrics", root / "additional"
            metrics.mkdir()
            additional.mkdir()
            features, labels, names, paths = validate_extraction(data)
            result = identify(features, labels, paths, names, list(range(2, 12)), metrics)
            self.assertEqual(result["query_images"], 10)
            self.assertEqual(result["rank1"], .5)
            confidence_intervals(metrics, additional)
            interval = json.loads((additional / "confidence_intervals.json").read_text())
            self.assertLessEqual(interval["rank1_ci95"][0], .5)
            self.assertGreaterEqual(interval["rank1_ci95"][1], .5)
            open_set(data, additional)
            opened = json.loads((additional / "open_set_metrics.json").read_text())
            self.assertEqual(len(opened["enrolled_identities"]), 5)
            self.assertEqual(len(opened["evaluation_unknown_identities"]), 5)
            self.assertFalse(set(opened["enrolled_identities"]) &
                             set(opened["evaluation_unknown_identities"]))
            error_analysis(data, metrics, additional)
            cases = json.loads((additional / "error_cases.json").read_text())
            self.assertEqual(cases["counts"], {"successes": 5, "failures": 5})
            for name in ("identification_successes.png", "identification_failures.png",
                         "per_identity_recall.png"):
                with Image.open(additional / name) as image:
                    image.verify()

    def test_evaluation_cli_reports_and_rejects_stale_additional_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = synthetic_data(root / "images")
            embeddings = root / "test_embeddings.pt"
            torch.save(data, embeddings)
            with patch("sys.argv", ["evaluate", "--embeddings", str(embeddings),
                                     "--output", str(root / "metrics")]):
                evaluate_main()
            for mode in ("open", "ci"):
                with patch("sys.argv", ["additional", "--base", str(root), "--mode", mode]):
                    additional_main()
            summary = report({"synthetic software check": root})
            self.assertIn("50.00%", summary)
            self.assertIn("bootstrap interval", summary)
            self.assertIn("final FPIR", summary)
            (root / "additional/source_signature.json").write_text(json.dumps({"different": True}))
            with patch("sys.argv", ["additional", "--base", str(root), "--mode", "open"]):
                with self.assertRaisesRegex(ValueError, "another extraction"):
                    additional_main()


if __name__ == "__main__":
    unittest.main()
