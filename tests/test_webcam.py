"""Webcam helpers and optional supplied-checkpoint checks, without opening a camera."""

import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.data.alignment import TEMPLATE, FaceAligner, align_face, similarity_matrix
from src.models.mobilefacenet import load_recognizer
from app.webcam2 import ROOT, crop_faces, face_tensor, load_library, match_face


class PipelineTest(unittest.TestCase):
    def test_known_people_matching(self):
        references = [torch.tensor([1., 0.]), torch.tensor([0., 1.]),
                      torch.tensor([0.8, 0.6])]
        names = ["Alice", "Bob", "Alice"]
        self.assertEqual(match_face(references[1], names, references, 0.6), ("Bob", 1.0))
        self.assertEqual(match_face(references[2], names, references, 0.6)[0], "Alice")
        self.assertEqual(match_face(-references[0], names, references, 0.6)[0], "Unknown")
        self.assertEqual(match_face(references[0], [], [], 0.6), ("Unknown", None))

    def test_library_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            person = Path(directory) / "Alice"
            person.mkdir()
            for name in ("one.jpg", "two.png", "group.jpg"):
                cv_image = np.zeros((20, 20, 3), dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(person / name), cv_image))
            (person / "broken.jpg").write_bytes(b"invalid image")
            face = torch.zeros(3, 112, 112)
            with patch("app.webcam2.detect_faces", side_effect=[([], []), ([face], []), ([face], [])]):
                names, references = load_library(Path(directory), None,
                                                lambda x: torch.ones(1, 128), "cpu", None)
            self.assertEqual(names, ["Alice", "Alice"])
            self.assertEqual(len(references), 2)

    def test_rgb_normalization(self):
        bgr = np.full((12, 10, 3), [0, 128, 255], dtype=np.uint8)
        tensor = face_tensor(bgr)
        self.assertEqual(tuple(tensor.shape), (3, 112, 112))
        torch.testing.assert_close(tensor[:, 0, 0],
                                   torch.tensor([127.5, 0.5, -127.5]) / 128)

    def test_clipped_and_empty_boxes(self):
        frame = np.zeros((20, 30, 3), dtype=np.uint8)
        aligner = Mock()
        aligner.align.return_value = np.zeros((224, 224, 3), dtype=np.uint8)
        faces, boxes = crop_faces(frame, [(-5, -5, 40, 40), (10, 10, 5, 5),
                                          (40, 0, 50, 10)], aligner)
        self.assertEqual(boxes, [(0, 0, 30, 20)])
        self.assertEqual(len(faces), 1)
        self.assertEqual(crop_faces(frame, [], aligner), ([], []))
        aligner.align.return_value = None
        faces, boxes = crop_faces(frame, [(0, 0, 20, 20)], aligner)
        self.assertEqual(faces, [None])
        self.assertEqual(boxes, [(0, 0, 20, 20)])

    def test_similarity_alignment(self):
        angle = 0.4
        rotation = np.array([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]])
        source = TEMPLATE @ rotation * 1.7 + [30, -20]
        matrix = similarity_matrix(source, TEMPLATE)
        restored = source @ matrix[:, :2].T + matrix[:, 2]
        np.testing.assert_allclose(restored, TEMPLATE, atol=1e-8)
        self.assertGreater(np.linalg.det(matrix[:, :2]), 0)
        image = np.full((224, 224, 3), 120, dtype=np.uint8)
        np.testing.assert_array_equal(align_face(image, TEMPLATE), image)
        shifted = align_face(image, TEMPLATE + [300, 0])
        self.assertEqual(int(shifted.max()), 0)
        for points in (np.zeros((5, 2)), np.full((5, 2), np.nan)):
            with self.assertRaises(ValueError):
                similarity_matrix(points, TEMPLATE)

    def test_actual_landmark_model(self):
        aligner = FaceAligner(ROOT / "app/assets/face_detection_yunet_2023mar.onnx")
        frame = np.zeros((320, 320, 3), dtype=np.uint8)
        self.assertIsNone(aligner.align(frame, (50, 50, 250, 250)))

    @unittest.skipUnless(
        (ROOT / "checkpoints/mobilefacenet_best.pt").is_file()
        and (ROOT / "checkpoints/best (1).pt").is_file(),
        "Local trained checkpoints are not distributed",
    )
    def test_actual_checkpoints(self):
        model = load_recognizer(ROOT / "checkpoints/mobilefacenet_best.pt", "cpu")
        torch.manual_seed(0)
        with torch.inference_mode():
            embeddings = model(torch.randn(2, 3, 112, 112))
        self.assertEqual(tuple(embeddings.shape), (2, 128))
        self.assertTrue(torch.isfinite(embeddings).all())
        torch.testing.assert_close(embeddings.norm(dim=1), torch.ones(2))
        self.assertAlmostEqual(float(embeddings[0] @ embeddings[0]), 1, places=5)
        detector = YOLO(ROOT / "checkpoints/best (1).pt")
        result = detector.predict(np.zeros((320, 320, 3), dtype=np.uint8),
                                  device="cpu", verbose=False, save=False)[0]
        self.assertEqual(result.boxes.xyxy.shape[1], 4)


if __name__ == "__main__":
    unittest.main()
