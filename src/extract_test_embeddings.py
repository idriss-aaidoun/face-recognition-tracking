"""Extract test embeddings with progress, provenance and resume support."""

import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from tqdm import tqdm

from src.data.face_dataset import build_transform
from src.models.mobilefacenet import MobileFaceNet

EXPECTED_TEST = (500, 169396)
CALIBRATION_IDENTITIES = 100


class TestFaces(Dataset):
    """Enumerate sorted identity/JPEG paths with stable labels and evaluation preprocessing."""
    def __init__(self, root):
        self.root = Path(root)
        self.identities = sorted(
            folder.name for folder in self.root.iterdir()
            if folder.is_dir()
        )
        self.samples = []
        self.transform = build_transform(training=False)

        for label, identity in enumerate(tqdm(
            self.identities, desc="Listing test images",
        )):
            for image in sorted((self.root / identity).glob("*.jpg")):
                self.samples.append((
                    image.relative_to(self.root).as_posix(),
                    label,
                ))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(self.root / path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


def file_hash(path):
    """Stream a file through SHA-256 without loading a checkpoint into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    """Extract normalized 128D test embeddings with checkpoint/manifest provenance.

    The default protocol checks 500 identities and 169396 images, excludes
    training identities and reserves 100 calibration identities. Matching
    partial files resume extraction; incompatible caches are rejected."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/mobilefacenet_arcface_long_warmup/best.pt",
    )
    parser.add_argument("--root", default="data/aligned/test")
    parser.add_argument("--train-metadata", default="data/splits/mobilefacenet/metadata.json")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--output", default="outputs/evaluation/mobilefacenet_long_warmup",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("Invalid batch size or worker count.")

    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True

    with open(args.train_metadata) as file:
        train_metadata = json.load(file)
    dataset = TestFaces(args.root)
    if (len(dataset.identities), len(dataset)) != EXPECTED_TEST:
        raise RuntimeError(
            f"Expected {EXPECTED_TEST[0]} identities / {EXPECTED_TEST[1]} images; "
            f"found {len(dataset.identities)} / {len(dataset)}."
        )

    overlap = set(dataset.identities) & set(train_metadata["class_to_idx"])
    if overlap:
        raise RuntimeError("Training/test identity overlap detected.")

    print("Hashing checkpoint...", flush=True)
    checkpoint_hash = file_hash(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    training_config = checkpoint.get("config", {})
    architecture = training_config.get("architecture", "mobilefacenet_prelu_128")

    manifest_hash = hashlib.sha256()
    for path, label in dataset.samples:
        manifest_hash.update(f"{path},{label}\n".encode())

    signature = {
        "checkpoint_sha256": checkpoint_hash,
        "manifest_sha256": manifest_hash.hexdigest(),
        "image_root": str(Path(args.root).resolve()),
        "images": len(dataset),
        "identities": len(dataset.identities),
        "embedding_dim": 128,
        "normalization": "(RGB_pixel - 127.5) / 128",
        "precision": ("CUDA autocast FP16; embeddings normalized in FP32"
                      if device.type == "cuda" else "CPU FP32; embeddings normalized in FP32"),
        "protocol_seed": 42,
    }

    identities = list(dataset.identities)
    random.Random(42).shuffle(identities)
    protocol = {
        "description": "Custom VGGFace2 identity-disjoint calibration/evaluation",
        "calibration_identities": sorted(identities[:CALIBRATION_IDENTITIES]),
        "evaluation_identities": sorted(identities[CALIBRATION_IDENTITIES:]),
    }

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    partial = output / "test_embeddings.partial.pt"
    final = output / "test_embeddings.pt"

    if final.exists():
        saved = torch.load(final, map_location="cpu", weights_only=False)
        if saved["signature"] != signature:
            raise RuntimeError("Existing extraction differs. Use another --output.")
        if saved["completed"] != len(dataset):
            raise RuntimeError("Final file has an unexpected image count.")
        print("Extraction already complete:", final)
        return

    embeddings = torch.empty(len(dataset), 128, dtype=torch.float32)
    labels = torch.tensor(
        [label for _, label in dataset.samples], dtype=torch.long,
    )
    completed = 0

    if partial.exists():
        print("Restoring partial extraction...", flush=True)
        saved = torch.load(partial, map_location="cpu", weights_only=False)
        if saved["signature"] != signature:
            raise RuntimeError("Partial extraction differs. Use another --output.")
        completed = saved["completed"]
        embeddings[:completed].copy_(saved["embeddings"])
        del saved
        print(f"Resuming from image {completed:,}/{len(dataset):,}")

    def save():
        """Atomically save completed embeddings and metadata to the resumable partial file."""
        temporary = output / "test_embeddings.writing.pt"
        torch.save({
            "signature": signature,
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "completed": completed,
            "embeddings": embeddings[:completed].clone(),
            "labels": labels[:completed].clone(),
            "paths": [
                path for path, _ in dataset.samples[:completed]
            ],
            "identities": dataset.identities,
            "protocol": protocol,
            "training_config": training_config,
        }, temporary)
        os.replace(temporary, partial)

    print(f"Loading final {architecture} weights...", flush=True)

    normalization = checkpoint.get("config", {}).get("normalization")
    if normalization is not None and normalization != signature["normalization"]:
        raise RuntimeError("Checkpoint normalization differs from this pipeline.")

    weights = checkpoint.get("model")
    if not isinstance(weights, dict):
        raise RuntimeError(
            "Expected checkpoint['model'] to contain a state_dict. "
            f"Available fields: {list(checkpoint)}"
        )

    if weights and all(key.startswith("module.") for key in weights):
        weights = {
            key.removeprefix("module."): value
            for key, value in weights.items()
        }

    if architecture != "mobilefacenet_prelu_128":
        raise ValueError(f"Unsupported architecture: {architecture}")
    model = MobileFaceNet(embedding_dim=128)
    model.load_state_dict(weights, strict=True)
    model = model.to(device).eval()
    del checkpoint, weights

    options = {}
    if args.workers:
        options.update(
            persistent_workers=True,
            prefetch_factor=2,
            multiprocessing_context="spawn",
        )

    loader = DataLoader(
        Subset(dataset, range(completed, len(dataset))),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        **options,
    )

    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    print(f"Calibration identities: {len(protocol['calibration_identities'])} | "
          f"Final evaluation identities: {len(protocol['evaluation_identities'])}")
    print("No training or classification head is used.", flush=True)

    progress = tqdm(
        total=len(dataset),
        initial=completed,
        desc="Extracting test embeddings",
        unit="img",
    )

    try:
        with torch.inference_mode():
            for batch_index, (images, _) in enumerate(loader, start=1):
                images = images.to(device, non_blocking=True)

                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    features = model(images)

                if features.shape != (len(images), 128):
                    raise RuntimeError("Unexpected embedding shape.")
                if not torch.isfinite(features).all().item():
                    raise RuntimeError("Non-finite embeddings.")
                if (features.float().norm(dim=1) < 1e-8).any().item():
                    raise RuntimeError("Zero-length embeddings.")

                features = F.normalize(features.float(), dim=1).cpu()
                end = completed + len(features)
                embeddings[completed:end].copy_(features)
                completed = end
                progress.update(len(features))

                if batch_index % 100 == 0:
                    save()

    except KeyboardInterrupt:
        save()
        progress.close()
        print("\nPartial extraction saved. Run the same command to resume.")
        return

    progress.close()
    save()
    os.replace(partial, final)

    metadata = {
        **signature,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "protocol": protocol,
    }
    temporary = output / "extraction_metadata.json.partial"
    temporary.write_text(json.dumps(metadata, indent=2))
    os.replace(temporary, output / "extraction_metadata.json")

    print("\nEXTRACTION COMPLETE")
    print("Embeddings:", tuple(embeddings.shape))
    print("Identities:", len(dataset.identities))
    print("Output:", final)


if __name__ == "__main__":
    main()
