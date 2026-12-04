"""Freeze a new aligned cohort, excluding training and previously exposed identities."""

import argparse
import hashlib
import json
import random
from pathlib import Path


def image_digest(root, identities):
    digest = hashlib.sha256()
    for identity in sorted(identities):
        images = sorted((root / identity).glob("*.jpg"))
        if len(images) < 6:
            raise ValueError(f"{identity}: need at least six aligned JPEGs")
        for image in images:
            digest.update(image.relative_to(root).as_posix().encode() + b"\0")
            with image.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def validate_cohort(cohort, training_identities):
    calibration = cohort["calibration_identities"]
    evaluation = cohort["evaluation_identities"]
    names = calibration + evaluation
    if (len(calibration) < 2 or len(evaluation) < 10
            or len(set(names)) != len(names)
            or set(names) & set(training_identities)
            or any(not isinstance(name, str) or not name
                   or name in (".", "..") or "/" in name or "\\" in name
                   or ":" in name for name in names)):
        raise ValueError("Invalid, overlapping, or insufficient cohort identities")
    return sorted(names)


def reserve(root, metadata, exposed_root, calibration_count, seed):
    if not root.is_dir() or not exposed_root.is_dir():
        raise FileNotFoundError("Both new and previously exposed image roots are required")
    excluded = set(metadata["class_to_idx"])
    excluded.update(p.name for p in exposed_root.iterdir() if p.is_dir())
    names = sorted(p.name for p in root.iterdir() if p.is_dir() and p.name not in excluded)
    if calibration_count < 2 or len(names) - calibration_count < 10:
        raise ValueError("Need >=2 calibration and >=10 evaluation identities after exclusions")
    random.Random(seed).shuffle(names)
    result = {
        "description": "Reserved cohort; do not tune on its evaluation identities",
        "image_root": str(root.resolve()),
        "seed": seed,
        "calibration_identities": sorted(names[:calibration_count]),
        "evaluation_identities": sorted(names[calibration_count:]),
        "excluded_exposed_root": str(exposed_root.resolve()),
        "limitations": "Name-based exclusions require consistent identity IDs across sources; "
                       "reservation cannot prove images were never previously inspected.",
    }
    validate_cohort(result, metadata["class_to_idx"])
    result["image_sha256"] = image_digest(root, names)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--exposed-root", type=Path, required=True)
    parser.add_argument("--train-metadata", type=Path,
                        default=Path("data/splits/mobilefacenet/metadata.json"))
    parser.add_argument("--calibration-identities", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.train_metadata.read_text())
    result = reserve(args.root, metadata, args.exposed_root,
                     args.calibration_identities, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
    print(f"Reserved cohort: {args.output}. Freeze it before model comparisons.")


if __name__ == "__main__":
    main()
