import json
from pathlib import Path
import tempfile
import unittest

from src.data.reserve_cohort import image_digest, reserve, validate_cohort
from src.defense_experiments import commands
from src.defense_report import report


class WorkflowTests(unittest.TestCase):
    def test_reservation_excludes_exposed_and_training_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images, exposed = root / "new", root / "exposed"
            images.mkdir()
            exposed.mkdir()
            (exposed / "old").mkdir()
            for name in ["train", "old"] + [f"new{i}" for i in range(12)]:
                folder = images / name
                folder.mkdir()
                for i in range(6):
                    (folder / f"{i}.jpg").write_bytes(f"{name}-{i}".encode())
            metadata = {"class_to_idx": {"train": 0}}
            cohort = reserve(images, metadata, exposed, 2, 42)
            names = validate_cohort(cohort, metadata["class_to_idx"])
            self.assertEqual(len(names), 12)
            self.assertNotIn("old", names)
            self.assertNotIn("train", names)
            self.assertEqual(cohort, reserve(images, metadata, exposed, 2, 42))
            (images / names[0] / "0.jpg").write_bytes(b"changed")
            self.assertNotEqual(cohort["image_sha256"], image_digest(images, names))
            cohort["evaluation_identities"][0] = "../escape"
            with self.assertRaises(ValueError):
                validate_cohort(cohort, {})

    def test_ablation_changes_only_margin_warmup_and_output(self):
        suite = list(commands("train", ["mobilefacenet", "no_margin_warmup"], Path("splits")))
        def settings(command):
            return dict(zip(command[3::2], command[4::2]))
        first, second = map(settings, suite)
        self.assertEqual(first.pop("--margin-warmup-steps"), "22092")
        self.assertEqual(second.pop("--margin-warmup-steps"), "0")
        first.pop("--output")
        second.pop("--output")
        self.assertEqual(first, second)

    def test_pending_report_and_comparison_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertIn("Pending", report({"baseline": root}))
            metrics = {
                "extraction_signature": {"checkpoint_sha256": "weights", "manifest_sha256": "images"},
                "identity_protocol": {"calibration_identities": ["cal"], "evaluation_identities": ["test"]},
                "identification": {"rank1": .9, "rank5": 1., "macro_f1": .8,
                                   "gallery_identities": 5, "query_images": 10},
                "verification": {"roc_auc": .95, "eer_approx": .1},
            }
            for name in ("a", "b"):
                base = root / name / "metrics"
                base.mkdir(parents=True)
                (base / "metrics.json").write_text(json.dumps(metrics))
                (base / "gallery.json").write_text(json.dumps({"test": ["test/1.jpg"]}))
            self.assertIn("90.00%", report({"a": root / "a", "b": root / "b"}))
            metrics["extraction_signature"]["manifest_sha256"] = "other images"
            (root / "b/metrics/metrics.json").write_text(json.dumps(metrics))
            with self.assertRaisesRegex(ValueError, "different manifest"):
                report({"a": root / "a", "b": root / "b"})


if __name__ == "__main__":
    unittest.main()
