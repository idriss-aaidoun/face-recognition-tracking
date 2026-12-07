"""Real tiny archives exercise the connected data workflow without network."""

import asyncio
from contextlib import chdir
import csv
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image
import torch

from src.data import extract, explore, explore_images, make_splits, prepare, verify
from src.data.alignment import TEMPLATE, align_face, similarity_matrix
from src.data.face_dataset import FaceDataset, build_transform


def run_cli(main, *args):
    with patch("sys.argv", ["fixture", *map(str, args)]):
        return main()


def add_bytes(archive, name, contents):
    info = tarfile.TarInfo(name)
    info.size = len(contents)
    archive.addfile(info, io.BytesIO(contents))


def write_source(images_per_identity=4):
    source = Path("data/source")
    (source / "data").mkdir(parents=True)
    (source / "meta").mkdir()
    rng = np.random.default_rng(42)
    with tarfile.open(source / "meta/bb_landmark.tar.gz", "w:gz") as landmarks:
        for split, start in (("train", 100000), ("test", 200000)):
            rows, paths = [], []
            with tarfile.open(source / f"data/vggface2_{split}.tar.gz", "w:gz") as images:
                for identity in range(start, start + 3):
                    for image in range(images_per_identity):
                        name = f"n{identity:06}/{image:04}"
                        stream = io.BytesIO()
                        pixels = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
                        Image.fromarray(pixels).save(stream, format="JPEG")
                        add_bytes(images, f"{split}/{name}.jpg", stream.getvalue())
                        paths.append(f"{name}.jpg")
                        row = {"NAME_ID": name}
                        for i, point in enumerate(TEMPLATE, 1):
                            row.update({f"P{i}X": point[0], f"P{i}Y": point[1]})
                        rows.append(row)
            text = io.StringIO(newline="")
            writer = csv.DictWriter(text, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
            add_bytes(landmarks, f"bb_landmark/loose_landmark_{split}.csv", text.getvalue().encode())
            (source / f"meta/{split}_list.txt").write_text("\n".join(paths) + "\n")


class DataPipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        context = chdir(temporary.name)
        context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        expected = patch.dict(prepare.EXPECTED_IMAGES, {"train": 12, "test": 12})
        expected.start()
        self.addCleanup(expected.stop)
        write_source()
        run_cli(extract.main)

    def test_extracted_data_and_default_exploration_paths_connect(self):
        run_cli(explore.main)
        lists = json.loads(Path("outputs/data_exploration/summary.json").read_text())
        self.assertEqual(lists["identity_overlap"], [])
        self.assertEqual(lists["test"]["unique_image_paths"], 12)
        report = explore_images.explore(sample_size=12)
        self.assertEqual(report["images_on_disk"], 12)
        self.assertEqual(report["identities_on_disk"], 3)
        self.assertEqual(report["sample_readable"], 12)
        self.assertTrue(report["completeness"]["complete"])
        for name in ("random_faces.png", "same_identity_faces.png", "identity_counts.png"):
            with Image.open(Path("outputs/image_exploration") / name) as image:
                image.verify()
        with patch.dict(verify.EXPECTED, {"test": (12, 3)}):
            self.assertTrue(asyncio.run(verify.verify_split("test", 2, 4)))
            Path("data/raw/test/n200000/0000.jpg").unlink()
            self.assertFalse(asyncio.run(verify.verify_split("test", 2, 4)))

    def test_notebook_uses_the_same_exploration_defaults(self):
        notebook = Path(__file__).resolve().parents[1] / "notebooks/01_data_exploration.ipynb"
        cells = ["".join(c["source"]) for c in json.loads(notebook.read_text())["cells"]
                 if c["cell_type"] == "code"]
        namespace = {}
        # The setup cell only establishes the repository cwd; execute the audit cell on fixtures.
        exec(compile(cells[1], str(notebook), "exec"), namespace)
        self.assertTrue(namespace["report"]["completeness"]["complete"])

    def test_alignment_splits_and_loader_work_together(self):
        run_cli(prepare.main, "--split", "both", "--workers", 2, "--limit", 0)
        raw = cv2.imread("data/raw/train/n100000/0000.jpg")
        aligned = cv2.imread("data/aligned/train/n100000/0000.jpg")
        self.assertEqual(aligned.shape, (224, 224, 3))
        self.assertLess(float(np.abs(aligned.astype(float) - raw).mean()), 10)
        # Rerunning preprocessing must reuse valid files without changing pixels.
        before = Path("data/aligned/train/n100000/0000.jpg").read_bytes()
        run_cli(prepare.main, "--split", "train", "--workers", 1, "--limit", 0)
        self.assertEqual(Path("data/aligned/train/n100000/0000.jpg").read_bytes(), before)
        run_cli(make_splits.main)
        run_cli(make_splits.main, "--output", "data/splits/repeat")
        splits = Path("data/splits/mobilefacenet")
        for name in ("train.csv", "val.csv", "metadata.json"):
            self.assertEqual((splits / name).read_bytes(), (Path("data/splits/repeat") / name).read_bytes())
        train = FaceDataset("data/aligned/train", splits / "train.csv", training=True)
        val = FaceDataset("data/aligned/train", splits / "val.csv")
        self.assertEqual((len(train), len(val)), (9, 3))
        self.assertFalse(set(p for p, _ in train.samples) & set(p for p, _ in val.samples))
        self.assertEqual(set(label for _, label in train.samples), {0, 1, 2})
        tensor, label = val[0]
        self.assertEqual(tuple(tensor.shape), (3, 112, 112))
        self.assertTrue(torch.isfinite(tensor).all())
        self.assertTrue(-1 <= tensor.min() <= tensor.max() <= 1)
        with self.assertRaises(FileExistsError):
            run_cli(make_splits.main)

    def test_alignment_geometry_and_bad_inputs(self):
        angle = .4
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        source = TEMPLATE @ rotation * .7 + [15, 20]
        matrix = similarity_matrix(source, TEMPLATE)
        np.testing.assert_allclose(source @ matrix[:, :2].T + matrix[:, 2], TEMPLATE, atol=1e-10)
        canvas = np.zeros((224, 224, 3), dtype=np.uint8)
        for point in source:
            cv2.circle(canvas, tuple(np.round(point).astype(int)), 3, (255, 255, 255), -1)
        aligned = align_face(canvas, source)
        for x, y in np.round(TEMPLATE).astype(int):
            self.assertGreater(aligned[y-3:y+4, x-3:x+4].max(), 200)
        for points in (np.zeros((5, 2)), np.full((5, 2), np.nan), np.ones((4, 2))):
            with self.assertRaises(ValueError):
                similarity_matrix(points, TEMPLATE)
        row = {"NAME_ID": "../escape"}
        self.assertEqual(prepare.process_image(row, "train", Path("data/aligned"))[1], "error")

    def test_incomplete_landmarks_do_not_report_success(self):
        path = prepare.get_landmark_csv("train")
        rows = path.read_text().splitlines()
        path.write_text("\n".join(rows[:-1]) + "\n")
        with self.assertRaisesRegex(SystemExit, "Some images failed"):
            run_cli(prepare.main, "--split", "train", "--workers", 1, "--limit", 0)

    def test_extraction_rejects_archive_path_traversal(self):
        with tarfile.open("unsafe.tar.gz", "w:gz") as archive:
            add_bytes(archive, "../escape.txt", b"should not be extracted")
        with self.assertRaises(tarfile.FilterError):
            extract.extract_archive(Path("unsafe.tar.gz"), Path("data/raw"))
        self.assertFalse(Path("data/escape.txt").exists())

    def test_normalization_matches_the_training_recipe(self):
        transform = build_transform(training=False)
        for pixel in (0, 127, 255):
            tensor = transform(Image.new("RGB", (224, 224), (pixel, pixel, pixel)))
            torch.testing.assert_close(tensor, torch.full_like(tensor, (pixel - 127.5) / 128))


if __name__ == "__main__":
    unittest.main()
