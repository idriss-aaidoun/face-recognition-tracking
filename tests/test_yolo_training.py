"""Train the real YOLO11n loop on tiny generated boxes, without performance claims."""

import csv
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(tempfile.gettempdir()) / "face-recognition-yolo-tests"))

import numpy as np
from PIL import Image, ImageDraw
import torch
import yaml
from ultralytics import YOLO

from src.train_yolo import train_yolo


class YoloTrainingTests(unittest.TestCase):
    def check_training(self, device):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset"
            # Allow AMP startup backoff, with one update attempt per minibatch.
            training_images = 256 if device == "0" else 4
            for split, count in (("train", training_images), ("val", 2)):
                for index in range(count):
                    image = dataset / "images" / split / f"{index}.jpg"
                    label = dataset / "labels" / split / f"{index}.txt"
                    image.parent.mkdir(parents=True, exist_ok=True)
                    label.parent.mkdir(parents=True, exist_ok=True)
                    canvas = Image.new("RGB", (64, 64), ((20 + index * 10) % 256, 30, 40))
                    ImageDraw.Draw(canvas).rectangle((16, 16, 48, 48), fill=(200, 150, 100))
                    canvas.save(image)
                    label.write_text("0 0.5 0.5 0.5 0.5\n")
            config = dataset / "data.yaml"
            config.write_text(yaml.safe_dump({"path": str(dataset), "train": "images/train",
                                              "val": "images/val", "names": {0: "face"}}))
            observed = {}

            def build_model(*args, **kwargs):
                model = YOLO(*args, **kwargs)

                def before_training(trainer):
                    observed["before"] = {
                        name: parameter.detach().cpu().clone()
                        for name, parameter in trainer.model.named_parameters() if parameter.requires_grad
                    }
                    observed["initial_scale"] = trainer.scaler.get_scale()
                    self.assertEqual(trainer.args.nbs, 2)
                    self.assertEqual(trainer.accumulate, 1)
                    self.assertEqual(next(trainer.model.parameters()).device.type,
                                     "cuda" if device == "0" else "cpu")
                    self.assertEqual(bool(trainer.amp), device == "0")

                def after_training(trainer):
                    parameters = dict(trainer.model.named_parameters())
                    observed["changed"] = [
                        name for name, initial in observed["before"].items()
                        if not torch.equal(initial, parameters[name].detach().cpu())
                    ]
                    observed["optimizer_steps"] = max(
                        (float(state["step"]) for state in trainer.optimizer.state.values() if "step" in state),
                        default=0,
                    )
                    observed["final_scale"] = trainer.scaler.get_scale()

                model.add_callback("on_train_start", before_training)
                model.add_callback("on_train_end", after_training)
                return model

            output = root / "run"
            # Skip only optional font fetching; the constructor, optimizer and validation run normally.
            with patch("src.train_yolo.YOLO", side_effect=build_model), \
                 patch("ultralytics.data.utils.check_font"):
                metrics = train_yolo(config, output, weights="yolo11n.yaml", epochs=1,
                                     batch_size=2, image_size=64, device=device, workers=0,
                                     amp=device == "0", plots=False, nominal_batch_size=2)
            diagnostic = (f"optimizer steps={observed['optimizer_steps']:g}; "
                          f"AMP scale={observed['initial_scale']:g}->{observed['final_scale']:g}; "
                          f"changed trainable tensors={len(observed['changed'])}")
            print("YOLO update check:", diagnostic, flush=True)
            self.assertGreater(observed["optimizer_steps"], 0, diagnostic)
            self.assertTrue(observed["changed"], diagnostic)
            for name in ("last.pt", "best.pt"):
                path = output / "weights" / name
                self.assertTrue(path.is_file())
                loaded = YOLO(path)
                self.assertEqual(loaded.names, {0: "face"})
                prediction = loaded.predict(str(dataset / "images/val/0.jpg"),
                                            imgsz=64, device=device, verbose=False)
                self.assertEqual(len(prediction), 1)
            with (output / "results.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            losses = [float(value) for key, value in rows[0].items() if "loss" in key]
            self.assertTrue(losses)
            self.assertTrue(np.isfinite(losses).all())
            self.assertTrue(all(np.isfinite(value) for value in metrics.results_dict.values()))
            with self.assertRaises(FileExistsError):
                train_yolo(config, output)

    def test_cpu_yolo_training_validation_and_checkpoint_reload(self):
        self.check_training("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for YOLO AMP training")
    def test_cuda_yolo_training_validation_and_checkpoint_reload(self):
        self.check_training("0")

    def test_invalid_nominal_batch_fails_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as directory, patch("src.train_yolo.YOLO") as model:
            config = Path(directory) / "data.yaml"
            config.write_text("names: {0: face}\n")
            with self.assertRaisesRegex(ValueError, "nominal_batch_size"):
                train_yolo(config, Path(directory) / "run", nominal_batch_size=0)
            model.assert_not_called()

    def test_missing_dataset_fails_before_loading_weights(self):
        with tempfile.TemporaryDirectory() as directory, patch("src.train_yolo.YOLO") as model:
            with self.assertRaises(FileNotFoundError):
                train_yolo(Path(directory) / "missing.yaml")
            model.assert_not_called()


if __name__ == "__main__":
    unittest.main()
