import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use("Agg")
import numpy as np
from PIL import Image
import torch


NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks/02_embedding_comparison.ipynb"


def make_caches(home):
    roots = [home / "aymane/face-recognition/outputs/evaluation/mobilefacenet_long_warmup",
             home / "aymane/face-recognition-defense/outputs/defense/mobilefacenet_no_arcface"]
    rng = np.random.default_rng(42)
    identities = [f"n{i:06}" for i in range(14)]
    labels = np.repeat(np.arange(14), 32)
    paths = [f"{name}/{i}.jpg" for name in identities for i in range(32)]
    for index, root in enumerate(roots):
        root.mkdir(parents=True, exist_ok=True)
        features = np.eye(128, dtype=np.float32)[labels] + rng.normal(
            0, .04 + .02 * index, (len(labels), 128),
        ).astype(np.float32)
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        torch.save({
            "embeddings": torch.from_numpy(features), "labels": torch.from_numpy(labels),
            "identities": identities, "paths": paths, "completed": len(labels),
            "signature": {"manifest_sha256": "synthetic-matched-images",
                          "normalization": "(RGB_pixel - 127.5) / 128",
                          "checkpoint_sha256": f"synthetic-model-{index}"},
            "protocol": {"description": "Synthetic software test, not project results",
                         "calibration_identities": identities[:2],
                         "evaluation_identities": identities[2:]},
        }, root / "test_embeddings.pt")
    return roots


def code_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return [cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "code"]


def run_notebook(home):
    make_caches(home)
    cells = code_cells()
    namespace = {}
    with patch.object(Path, "home", return_value=home):
        exec(compile(cells[0], str(NOTEBOOK), "exec"), namespace)
    for cell in cells[1:]:
        exec(compile(cell, str(NOTEBOOK), "exec"), namespace)
    return namespace


class EmbeddingNotebookTests(unittest.TestCase):
    def test_notebook_exports_matched_points_and_real_plot_files(self):
        with tempfile.TemporaryDirectory() as directory:
            namespace = run_notebook(Path(directory))
            output = namespace["OUTPUT"]
            exported = json.loads((output / "embedding_comparison.json").read_text())
            self.assertEqual(len(exported["selected_row_indices"]), 300)
            self.assertEqual(len(set(exported["selected_row_indices"])), 300)
            self.assertEqual(np.bincount(exported["plot_identity_labels"]).tolist(), [30] * 10)
            for model in exported["models"].values():
                self.assertEqual(np.asarray(model["coordinates"]).shape, (300, 2))
                self.assertTrue(np.isfinite(model["coordinates"]).all())
            with Image.open(output / "embedding_comparison.png") as image:
                image.verify()
            self.assertIn("<svg", (output / "embedding_comparison.svg").read_text())
            self.assertNotIn("paths", exported)

    def test_notebook_rejects_mismatched_images(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            roots = make_caches(home)
            second = roots[1] / "test_embeddings.pt"
            changed = torch.load(second, weights_only=True)
            changed["paths"][0] = "different/image.jpg"
            torch.save(changed, second)
            cells = code_cells()
            namespace = {}
            with patch.object(Path, "home", return_value=home):
                exec(compile(cells[0], str(NOTEBOOK), "exec"), namespace)
            with self.assertRaisesRegex(AssertionError, "Different image ordering"):
                exec(compile(cells[1], str(NOTEBOOK), "exec"), namespace)


if __name__ == "__main__":
    unittest.main()
