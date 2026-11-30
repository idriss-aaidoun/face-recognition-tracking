"""FaceDataset with visible progress while loading CSV manifests."""

import csv
from pathlib import Path

from tqdm import tqdm

from src.data.face_dataset import FaceDataset, build_transform


class ProgressFaceDataset(FaceDataset):
    def __init__(self, image_root, manifest, training=False):
        self.image_root = Path(image_root)
        self.transform = build_transform(training)
        manifest = Path(manifest)

        self.samples = []

        with manifest.open(
            "r", encoding="utf-8", newline=""
        ) as file, tqdm(
            total=manifest.stat().st_size,
            desc=f"Loading {manifest.name}",
            unit="B",
            unit_scale=True,
        ) as progress:

            def tracked_lines():
                for line in file:
                    progress.update(len(line.encode("utf-8")))
                    yield line

            for row in csv.DictReader(tracked_lines()):
                self.samples.append((
                    row["path"],
                    int(row["label"]),
                ))

        if not self.samples:
            raise ValueError(f"Empty manifest: {manifest}")

        tqdm.write(
            f"Loaded {len(self.samples):,} images from {manifest.name}"
        )
