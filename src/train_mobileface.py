"""Train MobileFaceNet + ArcFace with margin warmup and gradient diagnostics.
"""

import argparse
import hashlib
import json
import math
import os
import random
import signal
import shutil
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Sampler
from tqdm import tqdm

from src.data.face_dataset import FaceDataset
from src.models.mobilefacenet import MobileFaceNet
from src.models.arcface import ArcFaceHead


STOP = False


def request_stop(signum, frame):
    """Request a graceful stop after the current operation and checkpoint write."""
    global STOP
    STOP = True
    print(
        "\nStop requested. Finishing the current operation, then saving...",
        flush=True,
    )


class EpochSampler(Sampler):
    """Rebuild the shuffled image order and resume at a saved position."""

    def __init__(self, size, seed):
        self.size = size
        self.seed = seed
        self.epoch = 0
        self.start = 0

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.size, generator=generator)
        return iter(indices[self.start:].tolist())

    def __len__(self):
        return self.size - self.start


def split_digest(directory):
    """Fingerprint metadata.json, train.csv and val.csv to guard checkpoint resume."""
    digest = hashlib.sha256()
    for name in ("metadata.json", "train.csv", "val.csv"):
        digest.update(name.encode())
        with (directory / name).open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def make_loader(dataset, batch_size, workers, sampler=None):
    """Create a stable-order loader, using the supplied resumable sampler for training."""
    options = {}
    if workers:
        options.update(
            persistent_workers=True,
            prefetch_factor=2,
            multiprocessing_context="spawn",
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        **options,
    )


def save_history(history, output):
    """Atomically write completed-epoch losses and classification accuracy to history.json."""
    temporary = output / "history.json.partial"
    temporary.write_text(json.dumps(history, indent=2))
    os.replace(temporary, output / "history.json")


def plot_history(history, output):
    """Save a plot without requiring a graphical desktop."""
    if not history:
        return

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print(
            "Losses saved in history.json. Install matplotlib to plot them: "
            "python -m pip install matplotlib",
            flush=True,
        )
        return

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row.get("val_loss", float("nan")) for row in history]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train_loss, marker="o", label="Training loss")
    ax.plot(epochs, val_loss, marker="o", label="Validation loss")
    ax.set(
        xlabel="Epoch",
        ylabel="Cross-entropy loss",
        title="Recognition training and validation",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    temporary = output / "loss_curves.partial.png"
    fig.savefig(temporary, dpi=180)
    plt.close(fig)
    os.replace(temporary, output / "loss_curves.png")


@torch.inference_mode()
def validate(model, head, loader):
    """Return sample-weighted cross-entropy loss and unmodified-cosine classification accuracy.

    The caller sets the target margin before validation. A requested stop
    returns None so an incomplete pass is never recorded as a validation result."""
    model.eval()
    head.eval()

    device = next(model.parameters()).device
    correct = 0
    count = 0
    loss_sum = 0.0

    progress = tqdm(loader, desc="Validation", leave=False)

    for images, labels in progress:
        if STOP:
            return None

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            embeddings = model(images)
            margin_logits = head(embeddings, labels)

        # Same ArcFace objective as training, summed over images.
        batch_loss = F.cross_entropy(
            margin_logits.float(),
            labels,
            reduction="sum",
        )

        if not torch.isfinite(batch_loss).item():
            raise RuntimeError("Non-finite validation loss.")

        loss_sum += batch_loss.item()

        # Classification accuracy uses cosine scores WITHOUT the margin.
        cosine_logits = F.linear(
            F.normalize(embeddings.float(), dim=1),
            F.normalize(head.weight.float(), dim=1),
        )

        correct += (
            cosine_logits.argmax(dim=1) == labels
        ).sum().item()
        count += labels.numel()

    if count == 0:
        raise RuntimeError("Validation dataset is empty.")

    return {
        "loss": loss_sum / count,
        "accuracy": correct / count,
    }



@torch.no_grad()
def arcface_diagnostics(embeddings, labels, head, logits):
    """Metrics from the current minibatch before the optimizer update."""
    features = F.normalize(embeddings.detach().float(), dim=1)
    weights = F.normalize(head.weight.detach().float(), dim=1)
    cosine = F.linear(features, weights)
    target = cosine.gather(1, labels.long().unsqueeze(1)).squeeze(1)
    return {
        "target_cosine": float(target.mean().item()),
        "fallback_pct": float((target <= head.threshold).float().mean().item() * 100),
        "prototype_mean_norm": float(weights.mean(dim=0).norm().item()),
        "raw_top1_pct": float((cosine.argmax(dim=1) == labels).float().mean().item() * 100),
        "max_margin_logit": float(logits.detach().amax().item()),
    }


def gradient_norm(module):
    """Total unscaled L2 grad norm for one module, measured before clipping."""
    squared = 0.0
    for parameter in module.parameters():
        if parameter.grad is not None:
            squared += parameter.grad.detach().float().square().sum().item()
    return squared ** 0.5


def save_diagnostics(diagnostics, output):
    """Atomically write recorded margin, gradient, logit and optimizer diagnostics."""
    temporary = output / "diagnostics.json.partial"
    temporary.write_text(json.dumps(diagnostics, indent=2))
    os.replace(temporary, output / "diagnostics.json")


def main():
    """Train a randomly initialized MobileFaceNet or resume a matching training checkpoint.

    Both margin settings use the same normalized classifier and cross-entropy.
    Resume restores optimizer, scheduler, sampler position and RNG state;
    configuration/split mismatches are rejected. CUDA uses mixed precision."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--warmup-steps", type=int, default=1000)  # LR warmup
    parser.add_argument("--margin-warmup-steps", type=int, default=2000)
    parser.add_argument("--margin", type=float, default=0.5)
    parser.add_argument("--scale", type=float, default=64.0)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", default="data/splits/mobilefacenet")
    parser.add_argument(
        "--output",
        default="checkpoints/mobilefacenet_arcface_margin_warmup",
    )
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")

    if (
        args.epochs < 1
        or args.batch_size < 2
        or args.workers < 0
        or args.lr <= 0
        or args.warmup_steps < 0
        or args.margin_warmup_steps < 0
        or not (0.0 <= args.margin < math.pi / 2)
        or args.scale <= 0
        or args.log_every < 1
        or args.save_every < 1
    ):
        raise ValueError("Invalid training arguments.")

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = True

    splits = Path(args.splits)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    if args.resume is None and any(output.glob("*.pt")):
        raise RuntimeError(
            "Checkpoints already exist. Use --resume or a new --output."
        )

    with (splits / "metadata.json").open() as file:
        metadata = json.load(file)

    train_data = FaceDataset(
        metadata["image_root"],
        splits / "train.csv",
        training=True,
    )
    val_data = FaceDataset(
        metadata["image_root"],
        splits / "val.csv",
        training=False,
    )

    if len(train_data) % args.batch_size == 1:
        raise ValueError(
            "The final training batch would contain one image. "
            "Choose another batch size for BatchNorm."
        )

    sampler = EpochSampler(len(train_data), args.seed)

    train_loader = make_loader(
        train_data, args.batch_size, args.workers, sampler,
    )
    val_loader = make_loader(
        val_data, args.batch_size, args.workers,
    )

    steps_per_epoch = math.ceil(len(train_data) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs

    if args.warmup_steps >= total_steps:
        raise ValueError(
            "Warm-up must be shorter than the total training budget."
        )

    model = MobileFaceNet(embedding_dim=128).to(device)
    head = ArcFaceHead(
        embedding_dim=128,
        num_classes=metadata["num_classes"],
        scale=args.scale,
        margin=0.0 if args.margin_warmup_steps > 0 else args.margin,
    ).to(device)

    parameters = list(model.parameters()) + list(head.parameters())

    optimizer = torch.optim.SGD(
        parameters,
        lr=args.lr,
        momentum=0.9,
        weight_decay=4e-5,
    )

    def lr_factor(step):
        """Warm up the learning rate, then cosine-decay it to one percent of its starting value."""
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps

        progress = (
            (step - args.warmup_steps)
            / max(1, total_steps - args.warmup_steps)
        )
        progress = min(1.0, max(0.0, progress))
        return (
            0.01
            + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))
        )

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_factor,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    criterion = nn.CrossEntropyLoss()

    # Include the experiment settings so --resume cannot mix runs.
    config = {
        "architecture": "mobilefacenet_prelu_128",
        "num_classes": metadata["num_classes"],
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "seed": args.seed,
        "split_sha256": split_digest(splits),
        "normalization": "(RGB_pixel - 127.5) / 128",
        "margin": args.margin,
        "scale": args.scale,
        "margin_warmup_steps": args.margin_warmup_steps,
    }

    epoch = 0
    next_batch = 0
    global_step = 0
    best_accuracy = -1.0
    loss_sum = 0.0
    seen = 0
    history = []
    diagnostics = []

    if args.resume:
        # Only load training checkpoints you trust.
        checkpoint = torch.load(
            args.resume,
            map_location="cpu",
            weights_only=False,
        )

        if checkpoint["config"] != config:
            raise ValueError(
                "Checkpoint configuration or split does not match. "
                "Use the original training arguments."
            )

        model.load_state_dict(checkpoint["model"])
        head.load_state_dict(checkpoint["head"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])

        epoch = checkpoint["epoch"]
        next_batch = checkpoint["next_batch"]
        global_step = checkpoint["global_step"]
        best_accuracy = checkpoint["best_accuracy"]
        loss_sum = checkpoint["loss_sum"]
        seen = checkpoint["seen"]
        history = checkpoint["history"]
        diagnostics = checkpoint.get("diagnostics", [])

        random.setstate(checkpoint["python_rng"])
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])

        print(
            f"Restored {epoch} completed epochs; "
            f"{next_batch} batches processed in the current epoch.",
            flush=True,
        )

        # Recover history files if an earlier write was interrupted.
        save_history(history, output)
        save_diagnostics(diagnostics, output)

    def save(filename):
        """Atomically publish model, optimizer, progress, history and RNG state for resume."""
        state = {
            "config": config,
            "metadata": metadata,
            "model": model.state_dict(),
            "head": head.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "next_batch": next_batch,
            "global_step": global_step,
            "best_accuracy": best_accuracy,
            "loss_sum": loss_sum,
            "seen": seen,
            "history": history,
            "diagnostics": diagnostics,
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all(),
        }

        destination = output / filename
        temporary = destination.with_suffix(".pt.partial")
        torch.save(state, temporary)
        os.replace(temporary, destination)
        save_diagnostics(diagnostics, output)

    (output / "config.json").write_text(json.dumps(config, indent=2))
    repository = Path(__file__).resolve().parents[1]
    revision = (subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository,
                               capture_output=True, text=True, check=False)
                if shutil.which("git") else None)
    source_files = [Path(__file__),
                    repository / "src/models/mobilefacenet.py", repository / "src/models/arcface.py",
                    repository / "src/data/face_dataset.py"]
    environment = {
        "python": sys.version, "platform": platform.platform(),
        "packages": {name: version(name) for name in ("torch", "torchvision", "numpy", "Pillow")},
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "device": str(device), "cuda": torch.version.cuda,
        "git_revision": revision.stdout.strip() if revision and revision.returncode == 0 else None,
        "source_sha256": {p.relative_to(repository).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in source_files},
        "arguments": vars(args),
        "determinism": "Seeded; cudnn.benchmark=True; not bitwise deterministic",
    }
    (output / "run_environment.json").write_text(json.dumps(environment, indent=2))
    print("Architecture:", config["architecture"])
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU")
    print(f"Training images: {len(train_data):,}")
    print(f"Validation images: {len(val_data):,}")
    print("Classes:", metadata["num_classes"])
    print(f"ArcFace scale: {args.scale}, target margin: {args.margin}")
    print(f"Margin warmup: {args.margin_warmup_steps} steps (independent of LR warmup)")
    print("Checkpoints:", output)
    print("Press Ctrl+C once to save and stop.", flush=True)

    while epoch < args.epochs:
        model.train()
        head.train()

        sampler.epoch = epoch
        sampler.start = min(
            next_batch * args.batch_size,
            len(train_data),
        )

        if STOP:
            save("last.pt")
            print("Saved last.pt. Training stopped.", flush=True)
            return

        progress = tqdm(
            total=steps_per_epoch,
            initial=next_batch,
            desc=f"Epoch {epoch + 1}/{args.epochs}",
        )

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            # global_step counts attempted minibatches; it survives --resume.
            if args.margin_warmup_steps == 0:
                current_margin = args.margin
            else:
                current_margin = args.margin * min(
                    1.0, global_step / args.margin_warmup_steps
                )
            head.set_margin(current_margin)

            should_log = global_step == 0 or (global_step + 1) % args.log_every == 0
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                embeddings = model(images)
                logits = head(embeddings, labels)
                loss = criterion(logits, labels)

            metrics = (
                arcface_diagnostics(embeddings, labels, head, logits)
                if should_log else None
            )

            if not torch.isfinite(loss).item():
                raise RuntimeError(
                    "Non-finite training loss. Inspect the problem "
                    "before resuming the previous checkpoint."
                )

            scaler.scale(loss).backward()
            # Unscale exactly once. Measure each module BEFORE global clipping.
            scaler.unscale_(optimizer)
            if should_log:
                backbone_grad = gradient_norm(model)
                head_grad = gradient_norm(head)
            global_grad = nn.utils.clip_grad_norm_(parameters, max_norm=5.0)

            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()

            # Skip scheduler advancement if AMP skipped the update.
            amp_skipped = scaler.get_scale() < previous_scale
            if not amp_skipped:
                scheduler.step()

            if should_log:
                record = {
                    "step": global_step + 1,
                    "epoch": epoch + 1,
                    "lr": optimizer.param_groups[0]["lr"],
                    "margin": current_margin,
                    "loss": float(loss.item()),
                    "backbone_grad_norm": backbone_grad,
                    "head_grad_norm": head_grad,
                    "global_grad_norm_before_clip": float(global_grad.item()),
                    "amp_step_skipped": amp_skipped,
                    **metrics,
                }
                diagnostics.append(record)
                tqdm.write(
                    f"step={record['step']} m={current_margin:.3f} "
                    f"loss={record['loss']:.3f} "
                    f"target_cos={metrics['target_cosine']:.3f} "
                    f"fallback={metrics['fallback_pct']:.1f}% "
                    f"proto_mean={metrics['prototype_mean_norm']:.3f} "
                    f"raw_top1={metrics['raw_top1_pct']:.1f}% "
                    f"logits_max={metrics['max_margin_logit']:.2f} "
                    f"grad_backbone={backbone_grad:.3f} "
                    f"grad_head={head_grad:.3f} "
                    f"grad_total_preclip={global_grad.item():.3f} "
                    f"amp_skipped={amp_skipped}"
                )

            next_batch += 1
            global_step += 1
            loss_sum += loss.item() * labels.numel()
            seen += labels.numel()

            progress.update(1)
            if next_batch % 50 == 0:
                progress.set_postfix(
                    loss=f"{loss_sum / seen:.3f}",
                    lr=f"{optimizer.param_groups[0]['lr']:.6f}",
                )

            if global_step % args.save_every == 0 or STOP:
                save("last.pt")

            if STOP:
                progress.close()
                print("Saved last.pt. Training stopped.", flush=True)
                return

        progress.close()

        # Validate at the FULL target margin, not an easier intermediate margin.
        # The next training minibatch restores its scheduled margin.
        head.set_margin(args.margin)
        save("last.pt")
        val_metrics = validate(model, head, val_loader)

        if val_metrics is None or STOP:
            save("last.pt")
            print("Saved last.pt. Training stopped.", flush=True)
            return

        val_accuracy = val_metrics["accuracy"]
        record = {
            "epoch": epoch + 1,
            "train_loss": loss_sum / max(1, seen),
            "val_loss": val_metrics["loss"],
            "val_identity_top1": val_accuracy,
            "global_step": global_step,
        }
        history.append(record)

        print(
            f"\nEpoch {epoch + 1}: "
            f"train_loss={record['train_loss']:.4f} | "
            f"val_loss={record['val_loss']:.4f} | "
            f"val_top1={val_accuracy:.2%}",
            flush=True,
        )

        improved = val_accuracy > best_accuracy
        best_accuracy = max(best_accuracy, val_accuracy)

        epoch += 1
        next_batch = 0
        loss_sum = 0.0
        seen = 0

        save("last.pt")
        if improved:
            save("best.pt")

        save_history(history, output)
        plot_history(history, output)

    print(
        f"\nFinished. Best validation top-1: {best_accuracy:.2%}",
        flush=True,
    )
    save_history(history, output)
    plot_history(history, output)
    print("History:", output / "history.json")
    print("Diagnostics:", output / "diagnostics.json")
    print("Plot requires matplotlib:", output / "loss_curves.png")


if __name__ == "__main__":
    main()
