"""Run the existing trainer with visible startup progress."""

import hashlib
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from tqdm import tqdm

from src import train_mobileface as trainer
from src.data.face_dataset_progress import ProgressFaceDataset


def split_digest_with_progress(directory):
    directory = Path(directory)
    names = ("metadata.json", "train.csv", "val.csv")
    total = sum((directory / name).stat().st_size for name in names)
    digest = hashlib.sha256()

    with tqdm(
        total=total,
        desc="Checking dataset splits",
        unit="B",
        unit_scale=True,
    ) as progress:
        for name in names:
            digest.update(name.encode())
            with (directory / name).open("rb") as file:
                for chunk in iter(
                    lambda: file.read(1024 * 1024), b""
                ):
                    digest.update(chunk)
                    progress.update(len(chunk))

    return digest.hexdigest()


@contextmanager
def timed_stage(description):
    # Indeterminate: no misleading percentage for checkpoint deserialization.
    started = time.perf_counter()
    with tqdm(
        total=None,
        desc=description,
        bar_format="{desc} | elapsed: {elapsed}",
    ) as progress:
        yield
    tqdm.write(
        f"{description}: completed in "
        f"{time.perf_counter() - started:.1f}s"
    )


def main():
    tqdm.write("Starting MobileFaceNet training...")
    tqdm.write("Reading datasets, preparing GPU, and restoring state.")

    original_torch_load = trainer.torch.load

    def load_with_status(*args, **kwargs):
        with timed_stage("Loading training checkpoint"):
            return original_torch_load(*args, **kwargs)

    # Scoped overrides: the original training file stays unchanged.
    with (
        patch.object(trainer, "FaceDataset", ProgressFaceDataset),
        patch.object(trainer, "split_digest", split_digest_with_progress),
        patch.object(trainer.torch, "load", load_with_status),
    ):
        trainer.main()


if __name__ == "__main__":
    main()
