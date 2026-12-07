"""Run the actual trainer on tiny images, then evaluate its saved backbone."""

from contextlib import chdir
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from src.data import extract, make_splits, prepare
from src.evaluate_embeddings import main as evaluate_main
from src.evaluate_additional import main as additional_main
from src import extract_test_embeddings
from src.models.arcface import ArcFaceHead
from src.models.mobilefacenet import MobileFaceNet
from src import train_mobileface
from tests.test_data_pipeline import run_cli, write_source


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        for name in (signal.SIGINT, signal.SIGTERM):
            previous = signal.getsignal(name)
            self.addCleanup(signal.signal, name, previous)
        self.addCleanup(setattr, train_mobileface, "STOP", False)
        train_mobileface.STOP = False

    def check_training(self, device):
        with tempfile.TemporaryDirectory() as directory, chdir(directory):
            images_per_identity = 32 if device == "cuda" else 4
            write_source(images_per_identity)
            run_cli(extract.main, "--split", "train")
            with patch.dict(prepare.EXPECTED_IMAGES, {"train": 3 * images_per_identity}):
                run_cli(prepare.main, "--split", "train", "--limit", 0, "--workers", 1)
            run_cli(make_splits.main)
            metadata = json.loads(Path("data/splits/mobilefacenet/metadata.json").read_text())
            steps = (metadata["counts"]["train"] + 2) // 3
            configs = []
            for margin, warmup in ((.5, 2), (0., 0)):
                with self.subTest(device=device, margin=margin):
                    torch.manual_seed(42)
                    initial = MobileFaceNet().state_dict()
                    output = Path(f"checkpoints/margin_{margin}")
                    args = ["--device", device, "--epochs", 1, "--batch-size", 3,
                            "--workers", 0, "--warmup-steps", 0, "--margin", margin,
                            "--margin-warmup-steps", warmup, "--log-every", 1,
                            "--save-every", 2, "--output", output]
                    run_cli(train_mobileface.main, *args)
                    checkpoint = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
                    self.assertEqual(checkpoint["epoch"], 1)
                    self.assertEqual(checkpoint["global_step"], steps)
                    self.assertEqual(checkpoint["next_batch"], 0)
                    self.assertEqual(checkpoint["config"]["margin"], margin)
                    configs.append(checkpoint["config"])
                    self.assertTrue(any(not torch.equal(initial[key], value)
                                        for key, value in checkpoint["model"].items()
                                        if key.endswith("weight")))
                    for value in checkpoint["model"].values():
                        self.assertTrue(torch.isfinite(value).all())
                    history = json.loads((output / "history.json").read_text())
                    self.assertEqual(len(history), 1)
                    self.assertTrue(np.isfinite(history[0]["train_loss"]))
                    self.assertTrue(np.isfinite(history[0]["val_loss"]))
                    self.assertTrue(0 <= history[0]["val_identity_top1"] <= 1)
                    with Image.open(output / "loss_curves.png") as figure:
                        figure.verify()
                    records = json.loads((output / "diagnostics.json").read_text())
                    self.assertEqual([row["margin"] for row in records],
                                     [margin * min(1., step / warmup) if warmup else margin
                                      for step in range(steps)])
                    # AMP may skip initial overflows; at least one optimizer update must succeed.
                    self.assertTrue(any(not row["amp_step_skipped"] for row in records))
                    with self.assertRaisesRegex(RuntimeError, "Checkpoints already exist"):
                        run_cli(train_mobileface.main, *args)
                    run_cli(train_mobileface.main, *args, "--resume", output / "last.pt")
                    resumed = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
                    self.assertEqual(resumed["history"], checkpoint["history"])
                    for key in checkpoint["model"]:
                        torch.testing.assert_close(resumed["model"][key], checkpoint["model"][key])
                    with self.assertRaisesRegex(ValueError, "configuration or split"):
                        run_cli(train_mobileface.main, *args, "--resume", output / "last.pt", "--seed", 43)
                    self.evaluate_backbone(output / "best.pt", Path(f"outputs/margin_{margin}"), device)
            differences = {key for key in configs[0] if configs[0][key] != configs[1][key]}
            self.assertEqual(differences, {"margin", "margin_warmup_steps"})

    def evaluate_backbone(self, checkpoint, output, device):
        root = Path("data/heldout_fixture")
        rng = np.random.default_rng(2026)
        for identity in range(12):
            folder = root / f"n{300000 + identity}"
            folder.mkdir(parents=True, exist_ok=True)
            for photo in range(6):
                pixels = rng.integers(0, 256, (112, 112, 3), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"{photo}.jpg")
        args = ["--device", device, "--checkpoint", checkpoint, "--root", root,
                "--workers", 0, "--batch-size", 12, "--output", output]
        # Only the cohort sizes change for this fixture; the real CLI and model run unchanged.
        with patch.object(extract_test_embeddings, "EXPECTED_TEST", (12, 72)), \
             patch.object(extract_test_embeddings, "CALIBRATION_IDENTITIES", 2):
            run_cli(extract_test_embeddings.main, *args)
            cache = output / "test_embeddings.pt"
            data = torch.load(cache, map_location="cpu", weights_only=False)
            self.assertEqual(data["completed"], 72)
            torch.testing.assert_close(data["embeddings"].norm(dim=1), torch.ones(72), atol=1e-5, rtol=1e-5)
            before = cache.read_bytes()
            run_cli(extract_test_embeddings.main, *args)
            self.assertEqual(cache.read_bytes(), before)
            partial = dict(data, completed=12, embeddings=data["embeddings"][:12],
                           labels=data["labels"][:12], paths=data["paths"][:12])
            torch.save(partial, output / "test_embeddings.partial.pt")
            cache.unlink()
            run_cli(extract_test_embeddings.main, *args)
            restored = torch.load(cache, map_location="cpu", weights_only=False)
            torch.testing.assert_close(restored["embeddings"], data["embeddings"])
            self.assertEqual(restored["paths"], data["paths"])
        signature = data["signature"]
        run_cli(evaluate_main, "--embeddings", output / "test_embeddings.pt", "--output", output / "metrics")
        for mode in ("open", "ci"):
            run_cli(additional_main, "--base", output, "--mode", mode)
        result = json.loads((output / "metrics/metrics.json").read_text())
        self.assertTrue(0 <= result["verification"]["roc_auc"] <= 1)
        self.assertEqual(result["identification"]["gallery_identities"], 10)
        self.assertEqual(result["extraction_signature"], signature)

    def test_cpu_training_checkpoint_resume_and_evaluation_for_both_margins(self):
        self.check_training("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for the AMP training check")
    def test_cuda_amp_training_for_both_margins(self):
        self.check_training("cuda")

    def test_zero_margin_is_scaled_normalized_softmax(self):
        torch.manual_seed(42)
        features = torch.randn(4, 128)
        labels = torch.tensor([0, 1, 2, 0])
        head = ArcFaceHead(128, 3, margin=0)
        expected = 64 * F.linear(F.normalize(features, dim=1), F.normalize(head.weight, dim=1))
        torch.testing.assert_close(head(features, labels), expected)
        baseline = head(features, labels)
        head.set_margin(.5)
        logits = head(features, labels)
        targets = F.one_hot(labels, 3).bool()
        torch.testing.assert_close(logits[~targets], baseline[~targets])
        self.assertTrue(torch.all(logits[targets] < baseline[targets]))


if __name__ == "__main__":
    unittest.main()
