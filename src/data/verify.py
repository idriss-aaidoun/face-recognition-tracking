"""Verify VGGFace2 file presence concurrently, with bounded tasks."""

import argparse
import asyncio
from pathlib import Path, PurePosixPath

from tqdm import tqdm


EXPECTED = {
    "train": (3_141_890, 8_631),
    "test": (169_396, 500),
}


def check_batch(root: Path, paths: list[str]):
    """Check one batch without loading image pixels."""
    missing = 0
    errors = 0
    examples = []

    for relative in paths:
        try:
            if not (root / relative).is_file():
                missing += 1
                if len(examples) < 5:
                    examples.append(f"Missing: {relative}")
        except OSError as error:
            errors += 1
            if len(examples) < 5:
                examples.append(f"Error: {relative}: {error}")

    return len(paths), missing, errors, examples


async def verify_split(split, workers, batch_size):
    expected_images, expected_identities = EXPECTED[split]

    root = Path("data/raw") / split
    list_path = Path("data/source/meta") / f"{split}_list.txt"

    if not root.is_dir():
        raise FileNotFoundError(root)
    if not list_path.is_file():
        raise FileNotFoundError(list_path)

    identities = set()
    seen = set()
    pending = set()

    duplicates = 0
    total = 0
    checked = 0
    missing = 0
    errors = 0
    examples = []
    batch = []

    # At most "workers" filesystem-check tasks run concurrently.
    async def submit_batch(paths):
        return await asyncio.to_thread(check_batch, root, paths)

    with tqdm(
        total=expected_images,
        desc=f"Checking {split}",
        unit="img",
        unit_scale=True,
        dynamic_ncols=True,
    ) as progress:

        async def collect_completed():
            nonlocal pending, checked, missing, errors

            done, pending = await asyncio.wait(
                pending,
                return_when=asyncio.FIRST_COMPLETED,
            )

            for task in done:
                count, batch_missing, batch_errors, batch_examples = (
                    await task
                )

                checked += count
                missing += batch_missing
                errors += batch_errors

                examples.extend(batch_examples)
                del examples[5:]

                progress.update(count)
                progress.set_postfix(
                    missing=missing,
                    errors=errors,
                    refresh=False,
                )

        try:
            with list_path.open(encoding="utf-8-sig") as source:
                for line in source:
                    if not line.strip():
                        continue

                    relative = PurePosixPath(line.split()[0])

                    if relative.parts and relative.parts[0] == split:
                        relative = PurePosixPath(*relative.parts[1:])

                    if (
                        relative.is_absolute()
                        or ".." in relative.parts
                        or len(relative.parts) < 2
                    ):
                        raise ValueError(
                            f"Unexpected image path: {relative}"
                        )

                    key = relative.as_posix()
                    total += 1

                    if key in seen:
                        duplicates += 1
                    seen.add(key)

                    identities.add(relative.parts[0])
                    batch.append(key)

                    if len(batch) >= batch_size:
                        pending.add(
                            asyncio.create_task(submit_batch(batch))
                        )
                        batch = []

                        if len(pending) >= workers:
                            await collect_completed()

                if batch:
                    pending.add(
                        asyncio.create_task(submit_batch(batch))
                    )

                while pending:
                    await collect_completed()

        finally:
            # Retrieve pending results even if parsing raises an error.
            if pending:
                await asyncio.gather(
                    *pending, return_exceptions=True
                )

    print(f"\n{split.upper()} SUMMARY")
    print(f"Listed images:    {total:,}")
    print(f"Checked paths:    {checked:,}")
    print(f"Identities:       {len(identities):,}")
    print(f"Duplicate paths:  {duplicates:,}")
    print(f"Missing files:    {missing:,}")
    print(f"Filesystem errors:{errors:,}")

    for example in examples:
        print(example)

    passed = (
        total == expected_images
        and checked == total
        and len(identities) == expected_identities
        and duplicates == 0
        and missing == 0
        and errors == 0
    )

    print("Result:", "PASSED" if passed else "FAILED")
    return passed


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="both",
    )
    args = parser.parse_args()

    if args.workers < 1 or args.batch_size < 1:
        parser.error("workers and batch-size must be positive.")

    splits = (
        ("train", "test")
        if args.split == "both"
        else (args.split,)
    )

    passed = True

    for split in splits:
        split_passed = await verify_split(
            split, args.workers, args.batch_size
        )
        passed = passed and split_passed

    if not passed:
        raise SystemExit(1)

    print("\nAll requested file-presence checks passed.")


if __name__ == "__main__":
    asyncio.run(main())
