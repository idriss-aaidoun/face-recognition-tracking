"""Download and extract pinned WIDER FACE archives for the YOLO notebook."""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import stat
from zipfile import ZipFile

from huggingface_hub import hf_hub_download
from tqdm import tqdm


REPO_ID = "CUHK-CSE/wider_face"
REVISION = "833d07e7bf3860f294242312fe95eed0561eeb17"
SHA256 = {
    "WIDER_train.zip": "e23b76129c825cafae8be944f65310b2e1ba1c76885afe732f179c41e5ed6d59",
    "WIDER_val.zip": "f9efbd09f28c5d2d884be8c0eaef3967158c866a593fc36ab0413e4b2a58a17a",
    "wider_face_split.zip": "c7561e4f5e7a118c249e0a5c5c902b0de90bbf120d7da9fa28d99041f68a8a5c",
}
EXPECTED_IMAGES = {"train": 12880, "val": 3226}


def extract_zip(path, destination):
    """Check ZIP paths and publish each file only after its CRC check succeeds."""
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive:
        for member in tqdm(archive.infolist(), desc=f"Extracting {Path(path).name}", unit="file"):
            target = (destination / member.filename).resolve()
            if (not target.is_relative_to(destination) or "\\" in member.filename
                    or ":" in member.filename or ".." in Path(member.filename).parts
                    or stat.S_ISLNK(member.external_attr >> 16)):
                raise ValueError(f"Unsafe ZIP entry: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".partial")
            try:
                with archive.open(member) as source, temporary.open("wb") as output:
                    shutil.copyfileobj(source, output, length=1024 * 1024)
                os.replace(temporary, target)
            finally:
                temporary.unlink(missing_ok=True)


def download_archive(name, archive_dir):
    """Fetch a pinned public ZIP through the Hugging Face cache and verify its SHA-256."""
    print(f"Downloading or reusing: {name}", flush=True)
    path = Path(hf_hub_download(
        repo_id=REPO_ID, filename=f"data/{name}", repo_type="dataset",
        revision=REVISION, local_dir=str(archive_dir), token=False,
    ))
    print(f"Checking SHA-256: {name}", flush=True)
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != SHA256[name]:
        raise RuntimeError(f"Checksum mismatch: {path}. Remove this archive and download it again.")
    return path


def validate_layout(root, annotations_only=False):
    """Check official annotation counts and, unless annotations_only, exact image-path agreement."""
    for split, expected in EXPECTED_IMAGES.items():
        annotation = root / "wider_face_split" / f"wider_face_{split}_bbx_gt.txt"
        names = [line.strip() for line in annotation.read_text().splitlines()
                 if line.strip().lower().endswith(".jpg")]
        if len(names) != expected or len(set(names)) != expected:
            raise RuntimeError(f"Unexpected {split} annotation image count: {len(names)}; expected {expected}")
        if not annotations_only:
            image_root = root / f"WIDER_{split}" / "images"
            images = {path.relative_to(image_root).as_posix() for path in image_root.rglob("*.jpg")}
            if images != set(names):
                raise RuntimeError(f"{split} images do not match annotations: "
                                   f"{len(set(names) - images)} missing, {len(images - set(names))} unexpected")
        print(f"{split}: {expected:,} annotation entries" + (" and matching images" if not annotations_only else ""))


def main():
    """Download, checksum and extract WIDER FACE into the detection notebook layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-dir", type=Path, default=Path("data/source/wider_face"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw/wider_face"))
    parser.add_argument("--annotations-only", action="store_true",
                        help="Download and check only the small annotation ZIP; no image archives")
    args = parser.parse_args()
    archives = ["wider_face_split.zip"]
    if not args.annotations_only:
        archives += ["WIDER_train.zip", "WIDER_val.zip"]
    for name in archives:
        archive = download_archive(name, args.archive_dir)
        extract_zip(archive, args.output_dir)
    validate_layout(args.output_dir, args.annotations_only)
    print("WIDER FACE annotations ready:" if args.annotations_only else "WIDER FACE ready:",
          args.output_dir.resolve())
    if not args.annotations_only:
        print("Next: run preparation cells in notebooks/face_detection.ipynb")


if __name__ == "__main__":
    main()
