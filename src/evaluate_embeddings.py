"""Custom identity-disjoint face verification and identification evaluation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix
from threadpoolctl import threadpool_limits
from tqdm import tqdm


def validate_extraction(data):
    """Validate cached paths, labels, completed rows and identity partitions.

    Return normalized finite nonzero 128D features, labels, identity names
    and relative image paths. Overlap, duplicate paths and malformed caches
    raise ValueError before scoring."""
    features = np.asarray(data["embeddings"], dtype=np.float32)
    labels = np.asarray(data["labels"], dtype=np.int64)
    names, paths = data["identities"], data["paths"]
    calibration = data["protocol"]["calibration_identities"]
    evaluation = data["protocol"]["evaluation_identities"]
    if (features.ndim != 2 or features.shape[1] != 128
            or labels.shape != (len(features),)
            or len(paths) != len(features) or data["completed"] != len(features)
            or len(set(names)) != len(names)
            or set(labels.tolist()) != set(range(len(names)))
            or len(calibration) != len(set(calibration))
            or len(evaluation) != len(set(evaluation))
            or len(calibration) < 2 or len(evaluation) < 5
            or set(calibration) & set(evaluation)
            or set(calibration) | set(evaluation) != set(names)):
        raise ValueError("Invalid extraction or calibration/evaluation partition")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate image paths")
    for path, label in zip(paths, labels):
        parts = path.split("/")
        if (len(parts) != 2 or parts[0] != names[label]
                or "\\" in path or ":" in path or ".." in parts
                or not parts[1] or Path(path).is_absolute()):
            raise ValueError(f"Invalid image path: {path}")
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    if not np.isfinite(features).all() or np.any(norms < 1e-8):
        raise ValueError("Invalid embeddings")
    return features / norms, labels, names, paths


def negative_pair_count(groups, maximum):
    """Cap a requested negative-pair count at the number of unique cross-identity pairs."""
    lengths = [len(group) for group in groups]
    return min(maximum, (sum(lengths) ** 2 - sum(n * n for n in lengths)) // 2)


def make_pairs(groups, negative_count, seed):
    """Return unique index pairs and binary same-person labels using a fixed seed.

    Sample up to 100 genuine pairs per identity and negative_count impostor
    pairs. Images can appear in multiple pairs, so pair outcomes are correlated."""
    rng = np.random.default_rng(seed)
    lengths = np.array([len(group) for group in groups])

    if len(groups) < 2 or np.any(lengths < 2):
        raise ValueError("Need >=2 identities, each with >=2 images.")

    positive = []
    for indices in tqdm(groups, desc="Same-person pairs", leave=False):
        target = min(100, len(indices) * (len(indices) - 1) // 2)
        chosen = set()

        while len(chosen) < target:
            a, b = rng.choice(indices, 2, replace=False)
            pair = (min(int(a), int(b)), max(int(a), int(b)))
            if pair not in chosen:
                chosen.add(pair)
                positive.append(pair)

    capacity = (
        sum(map(int, lengths)) ** 2
        - sum(int(n) ** 2 for n in lengths)
    ) // 2
    if negative_count > capacity:
        raise ValueError("Too many unique negative pairs requested.")

    offsets = np.r_[0, np.cumsum(lengths)[:-1]]
    flat = np.concatenate(groups)
    negative, seen = [], set()

    with tqdm(
        total=negative_count, desc="Different-person pairs", leave=False,
    ) as progress:
        while len(negative) < negative_count:
            size = min(
                65536, max(1024, 2 * (negative_count - len(negative))),
            )
            first = rng.integers(len(groups), size=size)
            second = rng.integers(len(groups) - 1, size=size)
            second += second >= first

            a = flat[
                offsets[first]
                + (rng.random(size) * lengths[first]).astype(int)
            ]
            b = flat[
                offsets[second]
                + (rng.random(size) * lengths[second]).astype(int)
            ]

            for x, y in zip(a, b):
                pair = (min(int(x), int(y)), max(int(x), int(y)))
                if pair not in seen:
                    seen.add(pair)
                    negative.append(pair)
                    progress.update(1)
                    if len(negative) == negative_count:
                        break

    pairs = np.asarray(positive + negative, dtype=np.int64)
    truth = np.r_[
        np.ones(len(positive), dtype=np.int8),
        np.zeros(len(negative), dtype=np.int8),
    ]
    return pairs, truth


def pair_scores(features, pairs):
    """Compute clipped cosine scores for indexed pairs of normalized embeddings in batches."""
    scores = np.empty(len(pairs), dtype=np.float64)

    for start in tqdm(
        range(0, len(pairs), 16384), desc="Scoring pairs", leave=False,
    ):
        batch = pairs[start:start + 16384]
        values = np.einsum(
            "ij,ij->i",
            features[batch[:, 0]],
            features[batch[:, 1]],
        )
        scores[start:start + len(batch)] = np.clip(values, -1, 1)

    return scores


def far_threshold(negative_scores, target_far):
    # Acceptance: cosine >= threshold.
    # Conservative handling of ties at the calibration boundary.
    """Choose a conservative calibration cutoff for acceptance by score >= threshold.

    At most floor(target_far * number_of_scores) negatives may be accepted.
    The next representable float above the boundary handles tied scores
    conservatively. Calibration targets are not guaranteed final error rates."""
    values = np.sort(
        np.asarray(negative_scores, dtype=np.float64),
    )[::-1]
    if not len(values) or not np.isfinite(values).all() or not 0 <= target_far < 1:
        raise ValueError("Need finite negative scores and FAR in [0, 1)")
    allowed = int(np.floor(target_far * len(values)))
    return float(np.nextafter(values[allowed], np.inf))


def operating_metrics(truth, scores, threshold):
    """Compute TAR, FAR, FRR and a [different, same] confusion matrix at a fixed cutoff."""
    prediction = np.asarray(scores, dtype=np.float64) >= threshold
    cm = confusion_matrix(truth, prediction, labels=[0, 1])
    tn, fp, fn, tp = map(int, cm.ravel())

    return {
        "threshold": threshold,
        "tar": tp / (tp + fn),
        "far": fp / (fp + tn),
        "frr": fn / (tp + fn),
        "pair_accuracy": (tp + tn) / (tp + tn + fp + fn),
        "confusion_matrix": cm.tolist(),
        "matrix_order": "rows=true, columns=predicted; [different, same]",
    }


def identify(features, labels, paths, identities, selected_labels, output):
    """Write closed-set identification results using five gallery photos per identity.

    A seeded selection creates normalized mean prototypes. Other photos form
    image-disjoint queries, whose identities are all enrolled. Exports include
    Rank-1/5, macro metrics, predictions, per-identity metrics and gallery paths."""
    rng = np.random.default_rng(44)
    prototypes, queries, truths, gallery = [], [], [], {}

    for local_label, label in enumerate(selected_labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) <= 5:
            raise ValueError("Need >5 photos per evaluation identity.")

        reference, query = indices[:5], indices[5:]
        prototype = features[reference].mean(axis=0)
        norm = np.linalg.norm(prototype)
        if norm < 1e-8:
            raise ValueError("Zero-length gallery prototype.")

        prototypes.append(prototype / norm)
        queries.extend(query.tolist())
        truths.extend([local_label] * len(query))
        gallery[identities[label]] = [paths[i] for i in reference]

    prototypes = np.asarray(prototypes)
    queries = np.asarray(queries)
    truths = np.asarray(truths)
    names = [identities[i] for i in selected_labels]
    k = len(names)

    cm = np.zeros((k, k), dtype=np.int64)
    rank5_correct = 0

    with (output / "identification_predictions.csv").open(
        "w", newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "path", "true_identity", "predicted_identity", "cosine",
        ])

        for start in tqdm(
            range(0, len(queries), 2048), desc="Gallery identification",
        ):
            indices = queries[start:start + 2048]
            target = truths[start:start + len(indices)]

            scores = features[indices] @ prototypes.T
            prediction = scores.argmax(axis=1)
            top5 = np.argpartition(scores, k - 5, axis=1)[:, -5:]

            rank5_correct += int(
                (top5 == target[:, None]).any(axis=1).sum()
            )
            np.add.at(cm, (target, prediction), 1)

            writer.writerows(
                (
                    paths[index], names[t], names[p],
                    float(scores[row, p]),
                )
                for row, (index, t, p) in enumerate(
                    zip(indices, target, prediction)
                )
            )

    np.save(output / "identification_confusion.npy", cm)
    (output / "gallery.json").write_text(json.dumps(gallery, indent=2))
    (output / "identification_labels.json").write_text(
        json.dumps(names, indent=2)
    )

    tp = cm.diagonal().astype(float)
    precision = np.divide(
        tp, cm.sum(axis=0),
        out=np.zeros(k), where=cm.sum(axis=0) > 0,
    )
    recall = tp / cm.sum(axis=1)
    f1 = np.divide(
        2 * precision * recall, precision + recall,
        out=np.zeros(k), where=precision + recall > 0,
    )

    with (output / "identity_metrics.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            "identity", "query_images", "precision", "recall", "f1",
        ])
        writer.writerows(
            zip(names, cm.sum(axis=1), precision, recall, f1)
        )

    # Preview: 20 fixed randomly selected identities.
    # "Other identities" retains predictions outside these 20 columns.
    selected = np.sort(
        np.random.default_rng(45).choice(k, min(20, k), replace=False)
    )
    sub = cm[np.ix_(selected, selected)]
    outside = cm[selected].sum(axis=1) - sub.sum(axis=1)
    display = (
        np.c_[sub, outside]
        / cm[selected].sum(axis=1, keepdims=True)
    )

    fig, ax = plt.subplots(figsize=(12, 9))
    im = ax.imshow(display, vmin=0, vmax=1, cmap="Blues")
    ax.set_xticks(range(len(selected) + 1))
    ax.set_xticklabels(
        [names[i] for i in selected] + ["Other identities"],
        rotation=90,
    )
    ax.set_yticks(range(len(selected)))
    ax.set_yticklabels([names[i] for i in selected])
    ax.set(
        xlabel="Predicted identity", ylabel="True identity",
        title="Identification: fixed subset; normalized by true identity",
    )
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(output / "identification_confusion_preview.png", dpi=180)
    plt.close(fig)

    return {
        "gallery_identities": k,
        "gallery_images_per_identity": 5,
        "query_images": len(queries),
        "rank1": float(tp.sum() / cm.sum()),
        "rank5": rank5_correct / len(queries),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "protocol": (
            "closed-set; all query identities enrolled; "
            "gallery/query image-disjoint"
        ),
    }


def main():
    """Calibrate verification thresholds on reserved identities and export final recognition metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--embeddings",
        default=(
            "outputs/evaluation/mobilefacenet_long_warmup/"
            "test_embeddings.pt"
        ),
    )
    parser.add_argument(
        "--output",
        default="outputs/evaluation/mobilefacenet_long_warmup/metrics",
    )
    args = parser.parse_args()

    import torch
    torch.set_num_threads(4)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    print("Loading cached embeddings...", flush=True)
    data = torch.load(
        args.embeddings, map_location="cpu", weights_only=False,
    )

    features, labels, identities, paths = validate_extraction(data)

    calibration = set(data["protocol"]["calibration_identities"])
    evaluation = set(data["protocol"]["evaluation_identities"])

    cal_labels = [
        i for i, name in enumerate(identities) if name in calibration
    ]
    test_labels = [
        i for i, name in enumerate(identities) if name in evaluation
    ]
    cal_groups = [np.flatnonzero(labels == i) for i in cal_labels]
    test_groups = [np.flatnonzero(labels == i) for i in test_labels]

    with threadpool_limits(limits=4):
        print("Preparing calibration pairs...", flush=True)
        cal_pairs, cal_truth = make_pairs(
            cal_groups, negative_count=negative_pair_count(cal_groups, 100000), seed=42,
        )
        cal_scores = pair_scores(features, cal_pairs)

        print("Preparing final evaluation pairs...", flush=True)
        test_pairs, test_truth = make_pairs(
            test_groups, negative_count=negative_pair_count(test_groups, 200000), seed=43,
        )
        test_scores = pair_scores(features, test_pairs)

        np.savez_compressed(
            output / "verification_pairs.npz",
            calibration_pairs=cal_pairs,
            calibration_truth=cal_truth,
            calibration_scores=cal_scores,
            evaluation_pairs=test_pairs,
            evaluation_truth=test_truth,
            evaluation_scores=test_scores,
        )

        fpr, tpr, _ = roc_curve(
            test_truth, test_scores, drop_intermediate=False,
        )
        nearest = int(np.argmin(np.abs(fpr - (1 - tpr))))

        verification = {
            "roc_auc": float(roc_auc_score(test_truth, test_scores)),
            "eer_approx": float((fpr[nearest] + 1 - tpr[nearest]) / 2),
            "calibration_positive_pairs": int(cal_truth.sum()),
            "calibration_negative_pairs": int((cal_truth == 0).sum()),
            "evaluation_positive_pairs": int(test_truth.sum()),
            "evaluation_negative_pairs": int((test_truth == 0).sum()),
            "operating_points": [],
        }

        for target_far in (0.01, 0.001):
            threshold = far_threshold(
                cal_scores[cal_truth == 0], target_far,
            )
            verification["operating_points"].append({
                "target_calibration_far": target_far,
                "calibration": operating_metrics(
                    cal_truth, cal_scores, threshold,
                ),
                "evaluation": operating_metrics(
                    test_truth, test_scores, threshold,
                ),
            })

        identification = identify(
            features, labels, paths, identities, test_labels, output,
        )

    fig, ax = plt.subplots()
    ax.plot(
        fpr, tpr,
        label=f"AUC={verification['roc_auc']:.4f}",
    )
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.set(
        xlabel="False acceptance rate",
        ylabel="True acceptance rate",
        title="Verification ROC",
    )
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "verification_roc.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots()
    for value, name in ((0, "Different people"), (1, "Same person")):
        ax.hist(
            test_scores[test_truth == value],
            bins=80, density=True, alpha=0.5, label=name,
        )
    ax.set(
        xlabel="Cosine similarity",
        ylabel="Density",
        title="Evaluation pair scores",
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "similarity_distributions.png", dpi=180)
    plt.close(fig)

    point = verification["operating_points"][1]["evaluation"]
    cm = np.array(point["confusion_matrix"])

    fig, ax = plt.subplots()
    ax.imshow(cm, cmap="Blues")
    for (row, column), value in np.ndenumerate(cm):
        ax.text(
            column, row, str(value),
            ha="center", va="center", color="red",
        )
    ax.set_xticks([0, 1], ["Different", "Same"])
    ax.set_yticks([0, 1], ["Different", "Same"])
    ax.set(
        xlabel="Predicted", ylabel="True",
        title="Verification: threshold calibrated at FAR=0.1%",
    )
    fig.tight_layout()
    fig.savefig(output / "verification_confusion.png", dpi=180)
    plt.close(fig)

    report = {
        "extraction_signature": data["signature"],
        "identity_protocol": data["protocol"],
        "training_config": data.get("training_config", {}),
        "verification": verification,
        "identification": identification,
        "limitations": [
            "Custom protocol, not an official benchmark reproduction.",
            f"Thresholds selected only on {len(calibration)} calibration identities.",
            f"Final metrics use {len(evaluation)} separate evaluation identities.",
            "Verification samples up to 100 positive pairs per identity.",
            "Pairs are unique but share images and are not independent.",
            "Pair accuracy depends on positive/negative sampling proportions.",
            "Rank-1/5 are closed-set: no rejection of unenrolled identities.",
            "EER describes the evaluation ROC; it does not select a deployment threshold.",
        ],
    }

    (output / "metrics.json").write_text(json.dumps(report, indent=2))

    print("\nFINAL RESULTS")
    print(f"Verification AUC: {verification['roc_auc']:.6f}")
    print(f"Approximate EER: {verification['eer_approx']:.2%}")

    for operating in verification["operating_points"]:
        target = operating["target_calibration_far"]
        result = operating["evaluation"]
        print(
            f"Calibration FAR target={target:.2%} | "
            f"Evaluation TAR={result['tar']:.2%} | "
            f"Evaluation FAR={result['far']:.3%}"
        )

    print(f"Identification Rank-1: {identification['rank1']:.2%}")
    print(f"Identification Rank-5: {identification['rank5']:.2%}")
    print(f"Identification macro-F1: {identification['macro_f1']:.4f}")
    print("Results saved in:", output)


if __name__ == "__main__":
    main()
