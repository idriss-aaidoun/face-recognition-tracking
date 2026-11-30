"""Load aligned face images using saved train/validation manifests."""

import csv
from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode


class PaperNormalize:
    """Equivalent to (RGB pixel - 127.5) / 128 for pixels in [0,255]."""

    def __call__(self, tensor):
        return (tensor * 255.0 - 127.5) / 128.0


def build_transform(training=False):
    operations = [
        transforms.Resize(
            (112, 112),
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        ),
    ]
    if training:
        operations.append(transforms.RandomHorizontalFlip(p=0.5))

    operations.extend([
        transforms.ToTensor(),
        PaperNormalize(),
    ])
    return transforms.Compose(operations)


class FaceDataset(Dataset):
    def __init__(self, image_root, manifest, training=False):
        self.image_root = Path(image_root)
        self.transform = build_transform(training)

        with Path(manifest).open(newline="") as file:
            self.samples = [
                (row["path"], int(row["label"]))
                for row in csv.DictReader(file)
            ]

        if not self.samples:
            raise ValueError(f"Empty manifest: {manifest}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        relative_path, label = self.samples[index]

        with Image.open(self.image_root / relative_path) as image:
            tensor = self.transform(image.convert("RGB"))

        return tensor, label
