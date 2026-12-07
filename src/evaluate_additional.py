"""Additional face-recognition evaluation; never changes model weights."""

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import platform
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from src.evaluate_embeddings import far_threshold, validate_extraction


def write_json(path, value):
    """Write an indented JSON result to a path whose parent directory already exists."""
    path.write_text(json.dumps(value, indent=2))


def max_scores(features, indices, prototypes, description):
    """Return each selected query maximum cosine score and its gallery-prototype index."""
    scores = np.empty(len(indices), dtype=np.float64)
    predictions = np.empty(len(indices), dtype=np.int64)

    for start in tqdm(range(0, len(indices), 2048), desc=description):
        batch = indices[start:start + 2048]
        similarities = features[batch] @ prototypes.T
        predictions[start:start + len(batch)] = similarities.argmax(1)
        scores[start:start + len(batch)] = np.clip(
            similarities.max(1), -1, 1,
        )

    return scores, predictions


def threshold_for_fpir(scores, target):
    """Calibrate an unknown-search rejection cutoff with the same conservative tie rule as FAR."""
    return far_threshold(scores, target)


def open_set(data, output):
    """Export open-set identification using half the evaluation identities as enrolled.

    Other evaluation identities are unknown. Separate calibration identities
    select thresholds against the same fixed gallery. FPIR is per unknown
    search; TPIR requires acceptance and the correct first-ranked identity."""
    features, labels, names, paths = validate_extraction(data)

    cal_names = set(data["protocol"]["calibration_identities"])
    test_names = set(data["protocol"]["evaluation_identities"])

    if (
        cal_names & test_names
        or len(test_names) < 10
    ):
        raise ValueError("Invalid identity split.")

    rng = np.random.default_rng(2026)
    final_labels = np.array([
        i for i, name in enumerate(names) if name in test_names
    ])
    final_labels = rng.permutation(final_labels)

    midpoint = len(final_labels) // 2
    enrolled = np.sort(final_labels[:midpoint])
    unknown = np.sort(final_labels[midpoint:])
    calibration = np.array([
        i for i, name in enumerate(names) if name in cal_names
    ])

    gallery, prototypes, known_queries = {}, [], []

    for label in enrolled:
        indices = rng.permutation(np.flatnonzero(labels == label))

        if len(indices) <= 5:
            raise ValueError("Need >5 images per enrolled identity.")

        reference, query = indices[:5], indices[5:]
        prototype = features[reference].mean(0)
        norm = np.linalg.norm(prototype)

        if norm < 1e-8:
            raise ValueError("Zero-length gallery prototype.")

        prototypes.append(prototype / norm)
        known_queries.extend(query.tolist())
        gallery[names[label]] = [paths[i] for i in reference]

    prototypes = np.asarray(prototypes)
    known_queries = np.asarray(known_queries, dtype=np.int64)
    unknown_queries = np.flatnonzero(np.isin(labels, unknown))
    calibration_queries = np.flatnonzero(
        np.isin(labels, calibration)
    )

    cal_scores, cal_pred = max_scores(
        features, calibration_queries, prototypes,
        "Calibrating unknown rejection",
    )
    known_scores, known_pred = max_scores(
        features, known_queries, prototypes,
        "Searching enrolled people",
    )
    unknown_scores, unknown_pred = max_scores(
        features, unknown_queries, prototypes,
        "Searching unenrolled people",
    )

    correct = enrolled[known_pred] == labels[known_queries]
    points = []

    for target in (0.01, 0.001):
        threshold = threshold_for_fpir(cal_scores, target)
        known_accepted = known_scores >= threshold
        unknown_accepted = unknown_scores >= threshold

        points.append({
            "target_calibration_fpir": target,
            "threshold": threshold,
            "calibration_fpir": float(
                np.mean(cal_scores >= threshold)
            ),
            "evaluation_fpir": float(unknown_accepted.mean()),
            "unknown_rejection_rate": float(
                (~unknown_accepted).mean()
            ),
            "tpir_rank1": float(
                (known_accepted & correct).mean()
            ),
            "fnir_rank1": float(
                1 - (known_accepted & correct).mean()
            ),
            "known_rejection_rate": float(
                (~known_accepted).mean()
            ),
            "known_wrong_identity_accepted_rate": float(
                (known_accepted & ~correct).mean()
            ),
            "known_unknown_confusion_matrix": [
                [
                    int((~unknown_accepted).sum()),
                    int(unknown_accepted.sum()),
                ],
                [
                    int((~known_accepted).sum()),
                    int(known_accepted.sum()),
                ],
            ],
        })

    result = {
        "protocol": f"Custom open-set search; fixed {len(enrolled)}-person gallery",
        "enrolled_identities": [names[i] for i in enrolled],
        "evaluation_unknown_identities": [names[i] for i in unknown],
        "calibration_unknown_identities": sorted(cal_names),
        "gallery": gallery,
        "known_query_images": len(known_queries),
        "unknown_query_images": len(unknown_queries),
        "calibration_query_images": len(calibration_queries),
        "rank1_before_rejection": float(correct.mean()),
        "known_unknown_score_auc": float(roc_auc_score(
            np.r_[
                np.ones(len(known_scores)),
                np.zeros(len(unknown_scores)),
            ],
            np.r_[known_scores, unknown_scores],
        )),
        "operating_points": points,
        "notes": [
            "Calibration uses separate identities against the same fixed gallery.",
            "No final query score selects the thresholds.",
            "FPIR is per unknown search, not pairwise verification FAR.",
            "TPIR requires acceptance AND the correct rank-1 identity.",
            "The 2x2 matrix measures known/unknown status, not identity correctness.",
            "Half the evaluation identities are enrolled; the others are unknown.",
        ],
    }

    write_json(output / "open_set_metrics.json", result)

    with (output / "open_set_predictions.csv").open(
        "w", newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "cohort", "path", "true_identity",
            "best_candidate", "max_cosine",
        ])

        for cohort, indices, scores, prediction in (
            (
                "calibration_unknown",
                calibration_queries, cal_scores, cal_pred,
            ),
            (
                "evaluation_known",
                known_queries, known_scores, known_pred,
            ),
            (
                "evaluation_unknown",
                unknown_queries, unknown_scores, unknown_pred,
            ),
        ):
            writer.writerows(
                (
                    cohort, paths[i], names[labels[i]],
                    names[enrolled[p]], float(score),
                )
                for i, score, p in zip(indices, scores, prediction)
            )

    fig, ax = plt.subplots()
    ax.hist(
        known_scores, bins=70, density=True,
        alpha=0.5, label="Enrolled",
    )
    ax.hist(
        unknown_scores, bins=70, density=True,
        alpha=0.5, label="Unenrolled",
    )
    ax.axvline(
        points[1]["threshold"], linestyle="--", color="black",
        label="Threshold calibrated for FPIR=0.1%",
    )
    ax.set(
        xlabel="Maximum gallery cosine similarity",
        ylabel="Density",
        title="Open-set identification",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "open_set_scores.png", dpi=180)
    plt.close(fig)

    print("\nOPEN-SET RESULTS")
    for point in points:
        print(
            f"Calibration target FPIR="
            f"{point['target_calibration_fpir']:.2%} | "
            f"Final FPIR={point['evaluation_fpir']:.3%} | "
            f"Unknown rejected="
            f"{point['unknown_rejection_rate']:.2%} | "
            f"Correctly identified and accepted="
            f"{point['tpir_rank1']:.2%}"
        )


def confidence_intervals(metrics_directory, output):
    """Bootstrap identities 2000 times to estimate Rank-1 and macro-F1 intervals.

    The gallery and predictions stay fixed. These intervals exclude training
    seed variation, retraining and changes to gallery-photo selection."""
    with (metrics_directory / "identity_metrics.csv").open() as file:
        rows = list(csv.DictReader(file))

    support = np.array([
        int(row["query_images"]) for row in rows
    ])
    recall = np.array([float(row["recall"]) for row in rows])
    f1 = np.array([float(row["f1"]) for row in rows])
    correct = np.rint(recall * support)

    rng = np.random.default_rng(2026)
    rank1_samples, f1_samples = [], []

    for _ in tqdm(
        range(20), desc="Identity bootstrap: 2,000 resamples",
    ):
        indices = rng.integers(
            len(rows), size=(100, len(rows)),
        )
        rank1_samples.extend(
            (
                correct[indices].sum(1)
                / support[indices].sum(1)
            ).tolist()
        )
        f1_samples.extend(f1[indices].mean(1).tolist())

    result = {
        "method": "Percentile bootstrap; identities resampled as clusters",
        "resamples": 2000,
        "rank1": float(correct.sum() / support.sum()),
        "rank1_ci95": np.percentile(
            rank1_samples, [2.5, 97.5],
        ).tolist(),
        "macro_f1": float(f1.mean()),
        "macro_f1_ci95": np.percentile(
            f1_samples, [2.5, 97.5],
        ).tolist(),
        "scope": (
            "Earlier closed-set evaluation; "
            "conditional on its fixed gallery and predictions"
        ),
        "limitation": (
            "Does not include uncertainty from retraining "
            "or choosing different gallery photos."
        ),
    }

    write_json(output / "confidence_intervals.json", result)
    print(
        "\nCONFIDENCE INTERVALS\n"
        + json.dumps(result, indent=2)
    )


def error_analysis(data, metrics_directory, output):
    """Export local contact sheets with query, true reference, and predicted reference."""
    from PIL import Image, ImageDraw, ImageOps

    _, labels, names, paths = validate_extraction(data)
    root = Path(data["signature"]["image_root"])
    gallery = json.loads((metrics_directory / "gallery.json").read_text())
    truth_by_path = {path: names[label] for path, label in zip(paths, labels)}
    reference_paths = set()
    for name, references in gallery.items():
        if len(references) != 5 or any(truth_by_path.get(p) != name for p in references):
            raise ValueError("Gallery does not match the extraction")
        reference_paths.update(references)
    with (metrics_directory / "identification_predictions.csv").open(newline="") as stream:
        predictions = list(csv.DictReader(stream))
    seen = set()
    for row in predictions:
        path = row["path"]
        if (truth_by_path.get(path) != row["true_identity"]
                or path in reference_paths or path in seen
                or row["true_identity"] not in gallery
                or row["predicted_identity"] not in gallery
                or not np.isfinite(float(row["cosine"]))
                or not -1.00001 <= float(row["cosine"]) <= 1.00001):
            raise ValueError("Predictions do not match the gallery/extraction")
        seen.add(path)
    expected = {p for p, name in truth_by_path.items() if name in gallery} - reference_paths
    if seen != expected:
        raise ValueError("Incomplete identification predictions")
    rng = np.random.default_rng(42)
    counts, examples = {}, {}
    for category, correct in (("successes", True), ("failures", False)):
        rows = [r for r in predictions
                if (r["true_identity"] == r["predicted_identity"]) == correct]
        counts[category] = len(rows)
        selected = rng.choice(len(rows), min(8, len(rows)), replace=False)
        examples[category] = [rows[int(i)] for i in selected]
        if not len(selected):
            (output / f"identification_{category}.png").unlink(missing_ok=True)
            continue
        sheet = Image.new("RGB", (660, 190 * len(selected)), "white")
        draw = ImageDraw.Draw(sheet)
        for index, row in enumerate(examples[category]):
            columns = [
                (row["path"], f"Query: {row['true_identity']}"),
                (gallery[row["true_identity"]][0], "True gallery reference"),
                (gallery[row["predicted_identity"]][0],
                 f"Predicted: {row['predicted_identity']}"),
            ]
            for col, (path, title) in enumerate(columns):
                with Image.open(root / path) as image:
                    tile = ImageOps.contain(image.convert("RGB"), (150, 140))
                x, y = col * 220 + 8, index * 190
                sheet.paste(tile, (x, y + 22))
                draw.text((x, y + 3), title, fill="black")
                if col == 0:
                    draw.text((x, y + 165), f"Cosine: {float(row['cosine']):.3f}", fill="black")
        sheet.save(output / f"identification_{category}.png")
    write_json(output / "error_cases.json", {
        "counts": counts, "examples": examples,
        "selection": "Seed-42 random sample within successes and failures; at most 8 each",
        "notes": ["Reference shown is one of five photos, not the averaged prototype.",
                  "Images and identities stay local; review permission before sharing.",
                  "Describe visible conditions; images alone do not prove error causes."],
    })
    with (metrics_directory / "identity_metrics.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    values = np.asarray([float(row["recall"]) for row in rows])
    fig, ax = plt.subplots()
    ax.hist(values * 100, bins=20, range=(0, 100))
    ax.set(xlabel="Per-identity recall (%)", ylabel="Number of identities",
           title="Closed-set performance across identities")
    fig.tight_layout()
    fig.savefig(output / "per_identity_recall.png", dpi=180)
    plt.close(fig)


def init_quality_worker():
    """Disable nested OpenCV threads inside each image-quality worker process."""
    import cv2
    cv2.setNumThreads(1)


def image_quality(path):
    """Return Laplacian-variance sharpness and mean brightness after 112 x 112 RGB resizing."""
    import cv2
    from PIL import Image

    with Image.open(path) as image:
        rgb = np.asarray(
            image.convert("RGB").resize(
                (112, 112), Image.Resampling.BILINEAR,
            )
        )

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return (
        float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        float(gray.mean()),
    )


def quality_batches(pool, paths, root, description):
    """Yield quality measurements in bounded batches from a process pool."""
    with tqdm(
        total=len(paths), desc=description, unit="img",
    ) as progress:
        for start in range(0, len(paths), 512):
            batch = [
                str(root / path)
                for path in paths[start:start + 512]
            ]
            for result in pool.map(
                image_quality, batch, chunksize=16,
            ):
                progress.update(1)
                yield result


def quality_analysis(data, metrics_directory, output, workers):
    """Summarize query performance by calibration-defined brightness/sharpness bins."""
    root = Path(data["signature"]["image_root"])
    calibration = set(
        data["protocol"]["calibration_identities"]
    )
    calibration_paths = [
        path for path in data["paths"]
        if Path(path).parent.name in calibration
    ]

    with (
        metrics_directory / "identification_predictions.csv"
    ).open() as file:
        queries = list(csv.DictReader(file))

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=init_quality_worker,
        mp_context=mp.get_context("spawn"),
    ) as pool:
        cal_quality = np.asarray(list(quality_batches(
            pool, calibration_paths, root,
            "Calibration image quality",
        )))

        blur_low, blur_high = np.percentile(
            cal_quality[:, 0], [25, 75],
        )
        dark, bright = np.percentile(
            cal_quality[:, 1], [10, 90],
        )

        bins = {
            name: [0, 0] for name in (
                "blur_low", "blur_medium", "blur_high",
                "dark", "normal", "bright",
            )
        }

        with (output / "query_image_quality.csv").open(
            "w", newline="",
        ) as file:
            writer = csv.writer(file)
            writer.writerow([
                "path", "laplacian_variance",
                "brightness", "correct_rank1",
            ])

            measurements = quality_batches(
                pool,
                [row["path"] for row in queries],
                root,
                "Evaluation image quality",
            )

            for row, (blur, brightness) in zip(
                queries, measurements,
            ):
                correct = int(
                    row["true_identity"]
                    == row["predicted_identity"]
                )
                sharpness_bin = (
                    "blur_low" if blur < blur_low
                    else "blur_high" if blur > blur_high
                    else "blur_medium"
                )
                light_bin = (
                    "dark" if brightness < dark
                    else "bright" if brightness > bright
                    else "normal"
                )

                for name in (sharpness_bin, light_bin):
                    bins[name][0] += correct
                    bins[name][1] += 1

                writer.writerow([
                    row["path"], blur, brightness, correct,
                ])

    result = {
        "thresholds_calibrated_on_separate_identities": {
            "laplacian_variance_q25": float(blur_low),
            "laplacian_variance_q75": float(blur_high),
            "brightness_q10": float(dark),
            "brightness_q90": float(bright),
        },
        "groups": {
            name: {
                "images": count,
                "rank1": correct / count if count else None,
            }
            for name, (correct, count) in bins.items()
        },
        "notes": [
            "Quality measured on aligned faces resized to 112x112.",
            "blur_low means low Laplacian variance: potentially blurrier.",
            "Accuracy uses earlier closed-set predictions.",
            "Descriptive associations; identity and pose can confound them.",
            "Does not measure original face resolution or pose angles.",
        ],
    }

    write_json(output / "quality_metrics.json", result)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, names, title in (
        (
            axes[0],
            ["blur_low", "blur_medium", "blur_high"],
            "Laplacian variance",
        ),
        (
            axes[1],
            ["dark", "normal", "bright"],
            "Brightness",
        ),
    ):
        values = [
            result["groups"][name]["rank1"] for name in names
        ]
        ax.bar(
            names,
            [
                100 * value if value is not None else np.nan
                for value in values
            ],
        )
        ax.set(
            title=title, ylabel="Rank-1 (%)", ylim=(0, 100),
        )
        ax.tick_params(axis="x", labelrotation=15)

    fig.tight_layout()
    fig.savefig(output / "quality_accuracy.png", dpi=180)
    plt.close(fig)

    print("\nQUALITY RESULTS\n" + json.dumps(result, indent=2))


def speed_benchmark(data, output, device):
    """Measure recognition-model forward latency after warmup and device synchronization.

    Input loading, preprocessing, detection and gallery search are excluded;
    these numbers do not measure end-to-end camera latency."""
    import torch
    from PIL import Image
    from src.models.mobilefacenet import MobileFaceNet
    from src.data.face_dataset import build_transform

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA unavailable. Fix LD_LIBRARY_PATH "
            "or select --device cpu."
        )

    digest = hashlib.sha256()
    with open(data["checkpoint"], "rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b"",
        ):
            digest.update(chunk)

    if digest.hexdigest() != data["signature"]["checkpoint_sha256"]:
        raise RuntimeError(
            "Checkpoint changed since embedding extraction."
        )

    checkpoint = torch.load(
        data["checkpoint"],
        map_location="cpu",
        weights_only=False,
    )
    weights = checkpoint["model"]

    if weights and all(
        key.startswith("module.") for key in weights
    ):
        weights = {
            key.removeprefix("module."): value
            for key, value in weights.items()
        }

    architecture = checkpoint.get("config", {}).get("architecture", "mobilefacenet_prelu_128")
    if architecture != "mobilefacenet_prelu_128":
        raise ValueError(f"Unsupported architecture: {architecture}")
    model = MobileFaceNet(embedding_dim=128)
    model.load_state_dict(weights, strict=True)
    model = model.to(device).eval()
    del checkpoint, weights

    path = (
        Path(data["signature"]["image_root"])
        / data["paths"][0]
    )
    with Image.open(path) as image:
        inputs = build_transform(training=False)(
            image.convert("RGB")
        ).unsqueeze(0).to(device)

    def synchronize():
        """Wait for queued CUDA work before or after a timed forward pass."""
        if device == "cuda":
            torch.cuda.synchronize()

    timings = []

    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=device,
            dtype=torch.float16,
            enabled=device == "cuda",
        ),
    ):
        for _ in tqdm(range(50), desc="Inference warm-up"):
            model(inputs)

        synchronize()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()

        for _ in tqdm(
            range(500), desc="Batch-1 latency measurement",
        ):
            synchronize()
            start = time.perf_counter()
            model(inputs)
            synchronize()
            timings.append(
                (time.perf_counter() - start) * 1000
            )

    result = {
        "architecture": architecture,
        "device": (
            torch.cuda.get_device_name(0)
            if device == "cuda"
            else platform.processor() or platform.machine()
        ),
        "precision": (
            "mixed FP16/FP32" if device == "cuda" else "FP32"
        ),
        "batch_size": 1,
        "measured_iterations": 500,
        "mean_latency_ms": float(np.mean(timings)),
        "median_latency_ms": float(np.median(timings)),
        "p95_latency_ms": float(np.percentile(timings, 95)),
        "model_only_images_per_second": float(
            1000 / np.mean(timings)
        ),
        "parameters": sum(
            parameter.numel()
            for parameter in model.parameters()
        ),
        "model_tensor_mib": sum(
            value.numel() * value.element_size()
            for value in model.state_dict().values()
        ) / 1024**2,
        "peak_pytorch_allocated_mib": (
            torch.cuda.max_memory_allocated() / 1024**2
            if device == "cuda" else None
        ),
        "notes": [
            "Synchronized wall-clock forward latency; resident repeated batch-1 input.",
            "Excludes image reading, preprocessing, transfers, detection, alignment and gallery search.",
            "Model-only throughput is not complete-video FPS.",
            "PyTorch allocation is not total GPU memory usage.",
            "T4 measurements do not directly predict Jetson performance.",
        ],
    }

    write_json(output / "speed_metrics.json", result)
    print("\nSPEED RESULTS\n" + json.dumps(result, indent=2))


def main():
    """Run selected additional analyses after verifying extraction and report provenance."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["all", "open", "speed", "ci", "quality", "errors"],
        default="all",
    )
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--base",
        default="outputs/evaluation/mobilefacenet_long_warmup",
    )
    args = parser.parse_args()

    if args.workers < 1:
        raise ValueError("workers must be >=1")

    import torch
    torch.set_num_threads(4)

    base = Path(args.base)
    output = base / "additional"
    output.mkdir(parents=True, exist_ok=True)

    print("Loading existing embeddings...", flush=True)
    data = torch.load(
        base / "test_embeddings.pt",
        map_location="cpu",
        weights_only=False,
    )

    validate_extraction(data)

    with (base / "metrics" / "metrics.json").open() as file:
        previous_metrics = json.load(file)

    if previous_metrics["extraction_signature"] != data["signature"]:
        raise ValueError(
            "Previous metrics use another embedding extraction."
        )

    source_path = output / "source_signature.json"
    if source_path.exists() and json.loads(source_path.read_text()) != data["signature"]:
        raise ValueError("Additional outputs belong to another extraction; use a new directory")
    write_json(source_path, data["signature"])

    with threadpool_limits(limits=4):
        if args.mode in ("all", "open"):
            open_set(data, output)

        if args.mode in ("all", "ci"):
            confidence_intervals(base / "metrics", output)

        if args.mode in ("all", "quality"):
            quality_analysis(
                data, base / "metrics", output, args.workers,
            )

        if args.mode in ("all", "errors"):
            error_analysis(data, base / "metrics", output)

        if args.mode in ("all", "speed"):
            speed_benchmark(data, output, args.device)

    print("\nResults saved in:", output)


if __name__ == "__main__":
    main()
