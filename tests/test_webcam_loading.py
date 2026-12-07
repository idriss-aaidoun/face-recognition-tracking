from pathlib import Path
import tempfile
import unittest

import torch

from src.models.mobilefacenet import MobileFaceNet, load_recognizer


class WebcamLoadingTests(unittest.TestCase):
    def test_existing_model_format_and_invalid_preprocessing(self):
        torch.set_num_threads(1)
        model = MobileFaceNet()
        checkpoint = {
            "config": {"architecture": "mobilefacenet_prelu_128",
                       "normalization": "(RGB_pixel - 127.5) / 128"},
            "model": model.state_dict(),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(checkpoint, path)
            loaded = load_recognizer(path, "cpu")
            self.assertFalse(loaded.training)
            with torch.inference_mode():
                features = loaded(torch.randn(2, 3, 112, 112))
            self.assertEqual(tuple(features.shape), (2, 128))
            torch.testing.assert_close(features.norm(dim=1), torch.ones(2))
            for key, invalid in (("architecture", "wrong_model"), ("normalization", "wrong_transform")):
                original = checkpoint["config"][key]
                checkpoint["config"][key] = invalid
                torch.save(checkpoint, path)
                with self.assertRaises(ValueError):
                    load_recognizer(path, "cpu")
                checkpoint["config"][key] = original


if __name__ == "__main__":
    unittest.main()
