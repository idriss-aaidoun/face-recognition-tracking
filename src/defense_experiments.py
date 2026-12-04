"""Run the matched baseline/ablation suite; preview commands unless --execute is given."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


RUNS = {
    "mobilefacenet": ("mobilefacenet_prelu_128", 22092),
    "resnet18": ("resnet18_arcface_128", 22092),
    "no_margin_warmup": ("mobilefacenet_prelu_128", 0),
}


def commands(stage, runs, splits, cohort=None, device="cuda", mobile_checkpoint=None,
             output_root=Path("outputs/defense")):
    for name in runs:
        architecture, warmup = RUNS[name]
        checkpoint_dir = Path("checkpoints/defense") / name
        base = output_root / name
        if stage == "train":
            yield [sys.executable, "-m", "src.train_mobileface",
                   "--architecture", architecture, "--epochs", "20", "--batch-size", "128",
                   "--lr", "0.02", "--warmup-steps", "1000", "--margin-warmup-steps", str(warmup),
                   "--margin", "0.5", "--scale", "64", "--seed", "42",
                   "--splits", str(splits), "--output", str(checkpoint_dir)]
        else:
            checkpoint = (mobile_checkpoint if name == "mobilefacenet" and mobile_checkpoint
                          else checkpoint_dir / "best.pt")
            extract = [sys.executable, "-m", "src.extract_test_embeddings",
                       "--checkpoint", str(checkpoint), "--output", str(base),
                       "--train-metadata", str(splits / "metadata.json")]
            if cohort:
                extract.extend(["--cohort", str(cohort)])
            yield extract
            yield [sys.executable, "-m", "src.evaluate_embeddings", "--embeddings",
                   str(base / "test_embeddings.pt"), "--output", str(base / "metrics")]
            yield [sys.executable, "-m", "src.evaluate_additional", "--base", str(base),
                   "--mode", "all", "--device", device]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["train", "evaluate"], required=True)
    parser.add_argument("--run", choices=list(RUNS), action="append")
    parser.add_argument("--splits", type=Path, default=Path("data/splits/mobilefacenet"))
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--output-root", type=Path, default=Path("outputs/defense"))
    parser.add_argument("--mobile-checkpoint", type=Path,
                        help="Reuse an existing MobileFaceNet checkpoint during evaluation")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda",
                        help="Additional model-only timing device; extraction still requires CUDA")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    runs = list(dict.fromkeys(args.run or RUNS))
    if args.execute:
        required = [args.splits / "metadata.json"]
        if args.stage == "train":
            required.extend([args.splits / "train.csv", args.splits / "val.csv"])
        else:
            required.extend((args.mobile_checkpoint if name == "mobilefacenet" and args.mobile_checkpoint
                             else Path("checkpoints/defense") / name / "best.pt") for name in runs)
            if args.cohort:
                required.append(args.cohort)
            else:
                required.append(Path("data/aligned/test"))
        missing = [str(p) for p in required if not p.exists()]
        if missing:
            parser.error("Missing inputs: " + ", ".join(missing))
        if args.stage == "train":
            metadata = json.loads(required[0].read_text())
            if not Path(metadata["image_root"]).is_dir():
                parser.error("Training image_root is absent")
    for command in commands(args.stage, runs, args.splits, args.cohort,
                            args.device, args.mobile_checkpoint, args.output_root):
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, check=True)
    summary = [sys.executable, "-m", "src.defense_report"]
    for name in runs:
        summary.extend(["--run", f"{name}={args.output_root / name}"])
    print(shlex.join(summary), flush=True)
    if args.execute and args.stage == "evaluate":
        subprocess.run(summary, check=True)


if __name__ == "__main__":
    main()
