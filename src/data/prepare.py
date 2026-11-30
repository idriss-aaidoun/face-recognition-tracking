"""Align VGGFace2 faces using supplied five-point landmarks."""

import argparse
import csv
import io
import json
import os
import shutil
import tarfile

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# Avoid nested OpenCV threads inside the worker pool.
cv2.setNumThreads(1)

TEMPLATE = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float64) * 2.0

EXPECTED_IMAGES = {
    "train": 3_141_890,
    "test": 169_396,
}


def get_landmark_csv(split):
    """Extract the requested CSV atomically, without loading it into RAM."""
    destination = Path("data/metadata")
    destination.mkdir(parents=True, exist_ok=True)

    filename = f"loose_landmark_{split}.csv"
    target = destination / filename

    if target.is_file():
        return target

    temporary = target.with_suffix(".csv.partial")

    with tarfile.open(
        "data/source/meta/bb_landmark.tar.gz", "r:gz"
    ) as archive:
        source = archive.extractfile(f"bb_landmark/{filename}")

        if source is None:
            raise FileNotFoundError(filename)

        with source, temporary.open("wb") as output:
            shutil.copyfileobj(source, output)

    os.replace(temporary, target)
    return target


def similarity_matrix(source, target):
    """Fit translation, rotation and uniform scale without reflection."""
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)

    x = source - source_mean
    y = target - target_mean

    denominator = np.sum(x * x)
    if denominator < 1e-8:
        raise ValueError("Degenerate landmarks")

    u, singular_values, vt = np.linalg.svd(x.T @ y)

    correction = np.eye(2)
    correction[-1, -1] = np.linalg.det(u @ vt)

    rotation = u @ correction @ vt
    scale = np.sum(
        singular_values * np.diag(correction)
    ) / denominator

    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid alignment scale")

    linear = scale * rotation
    translation = target_mean - source_mean @ linear

    return np.column_stack([linear.T, translation])


def process_image(row, split, output_root):
    name = row["NAME_ID"]
    relative = Path(f"{name}.jpg")

    if relative.is_absolute() or ".." in relative.parts:
        return name, "error", "Invalid image path"

    source = Path("data/raw") / split / relative
    target = output_root / split / relative
    temporary = target.with_suffix(".partial.jpg")

    try:
        # Validate existing output before skipping it.
        if target.is_file():
            existing = cv2.imread(str(target))
            if existing is not None and existing.shape[:2] == (224, 224):
                return name, "existing", ""

        points = np.array([
            [float(row[f"P{i}X"]), float(row[f"P{i}Y"])]
            for i in range(1, 6)
        ])

        if not np.isfinite(points).all():
            raise ValueError("Non-finite landmark coordinates")

        image = cv2.imread(str(source))
        if image is None:
            raise ValueError("Image missing or unreadable")

        matrix = similarity_matrix(points, TEMPLATE)

        aligned = cv2.warpAffine(
            image,
            matrix,
            (224, 224),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )

        target.parent.mkdir(parents=True, exist_ok=True)

        if not cv2.imwrite(
            str(temporary),
            aligned,
            [cv2.IMWRITE_JPEG_QUALITY, 95],
        ):
            raise RuntimeError("Could not write aligned image")

        os.replace(temporary, target)
        return name, "created", ""

    except Exception as error:
        temporary.unlink(missing_ok=True)
        return name, "error", str(error)


def prepare_split(split, args):
    annotation_path = get_landmark_csv(split)
    counters = Counter()

    log_dir = Path("outputs/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    error_path = log_dir / f"alignment_{split}_errors.csv"

    total = EXPECTED_IMAGES[split]
    if args.limit:
        total = min(total, args.limit)

    with (
        annotation_path.open(
            encoding="utf-8-sig", newline=""
        ) as source,
        error_path.open("w", newline="") as error_file,
        ThreadPoolExecutor(max_workers=args.workers) as pool,
        tqdm(
            total=total,
            desc=f"Aligning {split}",
            unit="img",
            unit_scale=True,
        ) as progress,
    ):
        writer = csv.writer(error_file)
        writer.writerow(["image", "error"])

        reader = csv.DictReader(source)
        rows = islice(reader, args.limit) if args.limit else reader

        while True:
            # Bound queued work instead of creating millions of futures.
            batch = list(islice(rows, 512))
            if not batch:
                break

            results = pool.map(
                lambda row: process_image(
                    row, split, args.output_dir
                ),
                batch,
            )

            for name, status, message in results:
                counters[status] += 1

                if status == "error":
                    writer.writerow([name, message])

                progress.update(1)

            error_file.flush()
            progress.set_postfix(
                created=counters["created"],
                existing=counters["existing"],
                errors=counters["error"],
            )

    print(f"\n{split}: {dict(counters)}")
    print(f"Error log: {error_path}")

    return counters["error"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="train",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Number of images per split; 0 processes all images.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/aligned"),
    )
    args = parser.parse_args()

    if args.workers < 1 or args.limit < 0:
        parser.error("workers must be positive and limit nonnegative.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    recipe = {
        "method": "five_point_similarity_svd_v1",
        "image_size": 224,
        "template": TEMPLATE.tolist(),
        "jpeg_quality": 95,
        "border": "constant_black",
    }

    recipe_path = args.output_dir / "preprocessing.json"

    if recipe_path.exists():
        if json.loads(recipe_path.read_text()) != recipe:
            raise RuntimeError(
                "Output directory uses a different preprocessing recipe."
            )
    else:
        if any(args.output_dir.glob("*/*.jpg")) or any(
            args.output_dir.glob("*/*/*.jpg")
        ):
            raise RuntimeError(
                "Existing images have no preprocessing recipe. "
                "Use a new output directory."
            )

        recipe_path.write_text(json.dumps(recipe, indent=2))

    splits = (
        ("train", "test")
        if args.split == "both"
        else (args.split,)
    )

    passed = True
    for split in splits:
        passed = prepare_split(split, args) and passed

    if not passed:
        raise SystemExit(
            "Some images failed. Inspect the error logs before training."
        )


if __name__ == "__main__":
    main()
