"""Create reproducible image-disjoint train/validation manifests."""

import argparse
import csv
import json
import random
from pathlib import Path


def main():
    """Write seeded per-identity train/validation CSVs and metadata without replacing existing splits."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="data/aligned/train")
    parser.add_argument("--output", default="data/splits/mobilefacenet")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1")

    root = Path(args.root)
    output = Path(args.output)

    if not root.is_dir():
        raise FileNotFoundError(root)

    identities = sorted(
        directory for directory in root.iterdir()
        if directory.is_dir()
    )
    if not identities:
        raise RuntimeError("No identity folders found")

    output.mkdir(parents=True, exist_ok=True)
    destinations = [
        output / "train.csv",
        output / "val.csv",
        output / "metadata.json",
    ]
    if any(path.exists() for path in destinations):
        raise FileExistsError(
            "Split files already exist. Use a different --output "
            "to avoid replacing an existing experiment."
        )

    rng = random.Random(args.seed)
    class_to_idx = {}
    counts = {"train": 0, "val": 0}

    train_tmp = output / "train.csv.partial"
    val_tmp = output / "val.csv.partial"

    with train_tmp.open("w", newline="") as train_file, \
         val_tmp.open("w", newline="") as val_file:

        writers = {
            "train": csv.writer(train_file),
            "val": csv.writer(val_file),
        }
        for writer in writers.values():
            writer.writerow(["path", "label"])

        for label, directory in enumerate(identities):
            images = sorted(directory.glob("*.jpg"))

            if len(images) < 2:
                raise RuntimeError(
                    f"{directory.name}: need at least two images"
                )

            class_to_idx[directory.name] = label
            rng.shuffle(images)

            n_val = max(1, round(len(images) * args.val_fraction))
            n_val = min(n_val, len(images) - 1)

            for index, image in enumerate(images):
                split = "val" if index < n_val else "train"
                writers[split].writerow([
                    image.relative_to(root).as_posix(), label,
                ])
                counts[split] += 1

            if (label + 1) % 1000 == 0:
                print(
                    f"Processed {label + 1}/{len(identities)} identities",
                    flush=True,
                )

    train_tmp.replace(output / "train.csv")
    val_tmp.replace(output / "val.csv")

    metadata = {
        "image_root": str(root.resolve()),
        "seed": args.seed,
        "val_fraction": args.val_fraction,
        "num_classes": len(class_to_idx),
        "counts": counts,
        "class_to_idx": class_to_idx,
        "protocol": "image-disjoint validation; shared training identities",
    }

    metadata_tmp = output / "metadata.json.partial"
    metadata_tmp.write_text(json.dumps(metadata, indent=2))
    metadata_tmp.replace(output / "metadata.json")

    print(f"\nIdentities: {len(class_to_idx):,}")
    print(f"Training images: {counts['train']:,}")
    print(f"Validation images: {counts['val']:,}")
    print(f"Manifests saved in: {output}")


if __name__ == "__main__":
    main()
