"""Download the VGGFace2 repository at a fixed revision."""

import argparse
from pathlib import Path

from huggingface_hub import get_token, snapshot_download


REPO_ID = "ProgramComputer/VGGFace2"
REVISION = "ad5f6b5a5f560621fd7efb9b79c956d27d427a08"
REQUIRED_FILES = (
    "data/vggface2_train.tar.gz",
    "data/vggface2_test.tar.gz",
    "meta/identity_meta.csv",
    "meta/train_list.txt",
    "meta/test_list.txt",
    "meta/bb_landmark.tar.gz",
)


def main() -> None:
    """Download the pinned VGGFace2 files and reject missing or empty archives/metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/source"),
    )
    args = parser.parse_args()

    if get_token() is None:
        raise SystemExit(
            "Authentication missing. Run 'hf auth login' first."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Repository: {REPO_ID}", flush=True)
    print(f"Revision: {REVISION}", flush=True)
    print(f"Destination: {args.output_dir.resolve()}", flush=True)

    snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        revision=REVISION,
        local_dir=str(args.output_dir),
        token=True,
        max_workers=2,
        allow_patterns=list(REQUIRED_FILES),
    )

    for relative_path in REQUIRED_FILES:
        path = args.output_dir / relative_path
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Missing or empty file: {path}")

    print("Download complete; required files are present.", flush=True)


if __name__ == "__main__":
    main()
