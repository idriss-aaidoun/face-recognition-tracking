"""Extract VGGFace2 archives without loading all members into memory."""

import argparse
import tarfile
from pathlib import Path


def extract_archive(archive_path: Path, destination: Path) -> None:
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)

    print(f"Extracting {archive_path}...", flush=True)
    files = 0

    # Streaming mode suits archives containing millions of files.
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            archive.extract(member, path=destination, filter="data")

            if member.isfile():
                files += 1
                if files % 100_000 == 0:
                    print(f"  {files:,} files extracted", flush=True)

    print(f"Complete: {files:,} files extracted.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path("data/source/data"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
    )
    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="both",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    splits = ("train", "test") if args.split == "both" else (args.split,)

    for split in splits:
        extract_archive(
            args.archive_dir / f"vggface2_{split}.tar.gz",
            args.output_dir,
        )


if __name__ == "__main__":
    main()
