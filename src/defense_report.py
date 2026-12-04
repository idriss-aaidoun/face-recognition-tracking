"""Build a slide-ready results table from real run artifacts, marking missing runs pending."""

import argparse
import json
import math
from pathlib import Path


def load_optional(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def percent(value):
    if not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid rate: {value}")
    return f"{value:.2%}"


def report(runs):
    lines = ["# Defense experiment results", "",
             "Generated from saved artifacts. Pending means no result was available; "
             "it is not a zero score. Existing aggregate results remain in reports/metrics.json.", "",
             "| Run | Status | Rank-1 | Rank-5 | Macro-F1 | ROC AUC | EER |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    completed = []
    for name, base in runs.items():
        metrics = load_optional(base / "metrics/metrics.json")
        if metrics is None:
            lines.append(f"| {name} | Pending | - | - | - | - | - |")
            continue
        signature = metrics["extraction_signature"]
        if not signature.get("checkpoint_sha256") or not signature.get("manifest_sha256"):
            raise ValueError(f"Missing provenance for {name}")
        identity, verification = metrics["identification"], metrics["verification"]
        auc = verification["roc_auc"]
        percent(auc)
        lines.append(f"| {name} | Recorded | {percent(identity['rank1'])} | "
                     f"{percent(identity['rank5'])} | {percent(identity['macro_f1'])} | "
                     f"{auc:.4f} | {percent(verification['eer_approx'])} |")
        completed.append((name, base, metrics))
    if len(completed) > 1:
        reference = completed[0]
        for name, base, metrics in completed[1:]:
            left, right = reference[2], metrics
            for key in ("manifest_sha256", "cohort_sha256", "image_sha256"):
                if left["extraction_signature"].get(key) != right["extraction_signature"].get(key):
                    raise ValueError(f"Cannot compare {reference[0]} and {name}: different {key}")
            if left["identity_protocol"] != right["identity_protocol"]:
                raise ValueError("Cannot compare different identity partitions")
            gallery = load_optional(base / "metrics/gallery.json")
            if gallery is None or gallery != load_optional(reference[1] / "metrics/gallery.json"):
                raise ValueError("Cannot compare missing or different galleries")
    lines.extend(["", "## Comparison qualifications", "",
                  "ResNet18 uses ImageNet initialization and full fine-tuning with ArcFace. "
                  "It is a transfer-learning baseline, not a pure backbone-only ablation. "
                  "Both backbones use the same aligned 112 x 112 inputs and pixel normalization.", "",
                  "A margin-warmup ablation requires identical settings except margin_warmup_steps. "
                  "Compare final recognition metrics; first-epoch training losses use different objectives.", ""])
    if len(completed) > 1:
        configs = [m.get("training_config", {}) for _, _, m in completed]
        keys = ("num_classes", "split_sha256", "batch_size", "epochs", "lr", "warmup_steps",
                "seed", "normalization", "margin", "scale")
        if all(all(key in config for key in keys) for config in configs):
            if any(any(config[key] != configs[0][key] for key in keys) for config in configs[1:]):
                raise ValueError("Training splits or controlled training settings differ")
            lines.extend(["Saved training settings match for the controlled budget and data fields. "
                          "Only architecture/initialization and the intended margin-warmup setting "
                          "may differ; equal epochs do not imply equal compute cost.", ""])
        else:
            lines.extend(["Training-budget comparability is unverified: one or more runs lack "
                          "complete saved training settings. Do not claim a controlled comparison.", ""])
    for name, base, metrics in completed:
        signature = metrics["extraction_signature"]
        config = metrics.get("training_config", {})
        lines.extend([f"## {name}", "",
                      f"- Gallery: {metrics['identification']['gallery_identities']} identities; "
                      f"queries: {metrics['identification']['query_images']}.",
                      f"- Checkpoint SHA-256: `{signature['checkpoint_sha256']}`.",
                      f"- Architecture: `{config.get('architecture', 'not recorded')}`.",
                      f"- Training split SHA-256: `{config.get('split_sha256', 'not recorded')}`.",
                      f"- Margin warmup: {config.get('margin_warmup_steps', 'not recorded')} steps."])
        for point in metrics["verification"].get("operating_points", []):
            lines.append(f"- Verification at calibration FAR target "
                         f"{percent(point['target_calibration_far'])}: final TAR "
                         f"{percent(point['evaluation']['tar'])}, final FAR "
                         f"{percent(point['evaluation']['far'])}.")
        source = load_optional(base / "additional/source_signature.json")
        for filename, title in (("confidence_intervals.json", "Confidence intervals"),
                                ("open_set_metrics.json", "Open-set recognition"),
                                ("speed_metrics.json", "Model-only speed"),
                                ("quality_metrics.json", "Quality analysis"),
                                ("error_cases.json", "Visual error analysis")):
            result = load_optional(base / "additional" / filename)
            if result is None:
                lines.append(f"- {title}: pending.")
                continue
            if source != signature:
                raise ValueError(f"Additional results for {name} use another extraction")
            if filename == "confidence_intervals.json":
                lo, hi = result["rank1_ci95"]
                lines.append(f"- Rank-1 95% identity-cluster bootstrap interval: "
                             f"{percent(lo)} to {percent(hi)}; conditional on the fixed gallery.")
            elif filename == "open_set_metrics.json":
                for point in result["operating_points"]:
                    lines.append(f"- Open-set calibration FPIR target "
                                 f"{percent(point['target_calibration_fpir'])}: final FPIR "
                                 f"{percent(point['evaluation_fpir'])}; TPIR Rank-1 "
                                 f"{percent(point['tpir_rank1'])}.")
            elif filename == "speed_metrics.json":
                latency = result["median_latency_ms"]
                if not math.isfinite(latency) or latency <= 0:
                    raise ValueError("Invalid measured latency")
                lines.append(f"- Model-only median latency: {latency:.2f} ms on "
                             f"{result['device']} ({result['precision']}); excludes the full pipeline.")
            elif filename == "error_cases.json":
                lines.append(f"- Query outcomes: {result['counts']['successes']} correct, "
                             f"{result['counts']['failures']} incorrect. Contact sheets stay local.")
            else:
                lines.append("- Quality analysis: available in the local run directory.")
        lines.append("")
    lines.extend(["## Research conclusions", "",
                  "Do not claim improvement from pending experiments. A comparison requires matched "
                  "images, partitions, gallery selection, and a documented training budget. "
                  "Report multiple seeds separately; do not treat correlated query images as independent.", "",
                  "No new result proves that a cohort was untouched by development. Establish that "
                  "procedurally before running the final evaluation. Tracking and end-to-end video "
                  "performance remain outside this report.", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="NAME=DIRECTORY")
    parser.add_argument("--output", type=Path, default=Path("reports/defense_results.md"))
    args = parser.parse_args()
    runs = {}
    for entry in args.run:
        name, separator, path = entry.partition("=")
        if (not separator or not name or not path or name in runs
                or any(c in name for c in "|\n\r`")):
            parser.error("Use unique NAME=DIRECTORY entries with plain names")
        runs[name] = Path(path)
    content = report(runs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(content, encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
