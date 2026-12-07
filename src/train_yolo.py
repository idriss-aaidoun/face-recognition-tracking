"""Train YOLO11n on the prepared WIDER FACE dataset.

The notebook and CLI share this entry point. Production defaults reproduce the
repository's detector recipe; smoke tests use a tiny synthetic dataset instead.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def train_yolo(data, output="outputs/detection/yolo11_wider_face", *,
               weights="yolo11n.pt", epochs=50, batch_size=8, image_size=640,
               device=0, workers=2, amp=True, plots=True, nominal_batch_size=64):
    """Train and validate a detector, returning Ultralytics' detection metrics.

    Args:
        data: Prepared YOLO dataset YAML with image paths and the face class.
        output: New run directory for weights, results.csv and optional plots.
        weights: Initial checkpoint, or model YAML for random initialization.
        epochs, batch_size, image_size: Training budget and input resolution.
        device: CUDA index (for example 0) or "cpu".
        workers: Number of data-loader workers; use 0 for small checks.
        amp: Enable Ultralytics' hardware-checked automatic mixed precision.
        plots: Save training/validation figures when True.
        nominal_batch_size: Target effective batch size used for gradient accumulation.
            The full recipe uses 64; tiny smoke tests use their minibatch size.

    Raises:
        FileNotFoundError: If the prepared dataset YAML is missing.
        FileExistsError: If the requested output directory already exists.

    Initial .pt weights may be downloaded by Ultralytics on first use. Both
    best.pt and last.pt are saved under output/weights/. Small tests use the
    installed yolo11n.yaml architecture and do not require pretrained weights.
    """
    data, output = Path(data).resolve(), Path(output).resolve()
    if not data.is_file():
        raise FileNotFoundError(f"Missing {data}. Run the detection notebook's preparation cells first.")
    if output.exists():
        raise FileExistsError(f"Run directory already exists: {output}. Choose a new --output.")
    if nominal_batch_size < 1:
        raise ValueError("nominal_batch_size must be positive")
    model = YOLO(str(weights))
    return model.train(
        data=str(data), epochs=epochs, imgsz=image_size, batch=batch_size,
        device=device, workers=workers, amp=amp, plots=plots,
        optimizer="AdamW", lr0=0.002, max_det=1968, nbs=nominal_batch_size,
        save=True, save_period=1, project=str(output.parent), name=output.name,
        exist_ok=False,
    )


def main():
    """Parse CLI paths and training settings, then start a new detector run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed/wider_yolo/data.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/detection/yolo11_wider_face"))
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--nominal-batch-size", type=int, default=64,
                        help="Target effective batch size for gradient accumulation")
    parser.add_argument("--image-size", type=int, default=640)
    parser.add_argument("--device", default="0", help="CUDA index, or cpu")
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    train_yolo(args.data, args.output, weights=args.weights, epochs=args.epochs,
               batch_size=args.batch_size, image_size=args.image_size,
               device=args.device, workers=args.workers, nominal_batch_size=args.nominal_batch_size)


if __name__ == "__main__":
    main()
