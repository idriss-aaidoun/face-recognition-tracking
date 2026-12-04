# Experiments for a stronger project defense

The implementation adds executable workflows, not new benchmark results. The original aggregate remains in [reports/metrics.json](../reports/metrics.json). [The generated comparison report](../reports/defense_results.md) marks runs without artifacts as pending. Do not copy synthetic test scores into the defense.

## 1. Environment and required inputs

Use a regular Windows or Linux Python installation and install [requirements.txt](../requirements.txt). Training and embedding extraction require CUDA-enabled PyTorch; choose a compatible PyTorch installation for the target machine. The local verification environment uses CPU PyTorch and cannot perform the project's CUDA training. Tests need torch, torchvision, NumPy, Pillow, scikit-learn, threadpoolctl, Matplotlib, and tqdm. The quality-analysis mode additionally requires OpenCV.

Prepare VGGFace2 using the README. Required inputs include:

- `data/splits/mobilefacenet/{metadata.json,train.csv,val.csv}`.
- The aligned training images referenced by the manifests.
- `data/aligned/test/` for the historical 500-identity evaluation, or a separately reserved cohort.
- Trained checkpoints for each completed run.

Keep images, embeddings, individual predictions, and contact sheets under the ignored `data/`, `checkpoints/`, and `outputs/` directories. Only aggregate, reviewed results should be committed. No participant photos are automatically published.

## 2. Matched comparison and ablation

The suite in [src/defense_experiments.py](../src/defense_experiments.py) defines:

| Run | Backbone initialization | Objective | Margin warmup |
| --- | --- | --- | --- |
| `mobilefacenet` | Random MobileFaceNet | ArcFace + cross-entropy | 22,092 steps |
| `resnet18` | ImageNet-pretrained ResNet18; full fine-tuning | ArcFace + cross-entropy | 22,092 steps |
| `no_margin_warmup` | Random MobileFaceNet | ArcFace + cross-entropy | 0 steps |

All three use the same manifests, seed 42, 20 epochs, batch size 128, base LR 0.02, 1,000 LR warmup steps, SGD with momentum 0.9 and weight decay 0.00004, margin 0.5, scale 64, horizontal flipping, and 112 x 112 aligned RGB inputs normalized as `(pixel - 127.5) / 128`.

The ResNet18 baseline replaces the ImageNet classifier with a learned 128D projection and L2-normalizes its output. It reuses torchvision's [ResNet18 ImageNet1K V1 weights](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html); these download on first new baseline training. Extraction, checkpoint restoration, and tests instantiate without downloading pretrained weights.

This compares a scratch face model with a transferred model under the same face-training recipe. It does **not** isolate architecture from pretraining, reproduce the original softmax-only ResNet18 proposal, or give each model an independently tuned optimum. The shared input transform deliberately differs from torchvision's standard 224-pixel ImageNet inference transform. Equal epochs are not equal FLOPs or wall time. Report these qualifications alongside results.

```bash
# Preview; nothing runs until --execute is present.
python -m src.defense_experiments --stage train
python -m src.defense_experiments --stage train --execute
python -m src.defense_experiments --stage evaluate --execute
```

Checkpoints go to `checkpoints/defense/<run>/`; evaluations go to `outputs/defense/<run>/`. The evaluator uses the same fixed gallery and sampled-pair seeds across models. Training saves `config.json`, `history.json`, `run_environment.json`, diagnostics, and checkpoints. Environment metadata records package versions, GPU, CUDA version, source hashes, and the Git revision. Seeds improve repeatability; the current CUDA settings are not bitwise deterministic.

The direct trainer remains compatible with existing MobileFaceNet checkpoints and accepts `--architecture resnet18_arcface_128` for the baseline. For an interrupted run, rerun its printed training arguments with `--resume checkpoints/defense/<run>/last.pt`. The suite does not automatically overwrite or resume existing training checkpoints.

For a pure margin-warmup ablation, keep everything except `--margin-warmup-steps` and output directory identical. The 22,092-step setting matches the historical full-data run; it is not automatically one epoch on a smaller training subset. Do not reduce only the baseline's batch size or training budget. If hardware requires changes, apply them to all new runs and report them. Additional seeds can be run with the direct trainer and separate output directories; a single suite run does not estimate retraining variance.

## 3. Reuse the existing model for the first analyses

If the aligned test images and original training metadata are available, the local recognition checkpoint can be evaluated without retraining:

```bash
python -m src.defense_experiments --stage evaluate --run mobilefacenet --mobile-checkpoint checkpoints/mobilefacenet_best.pt --execute
```

The checkpoint hash should match the recorded aggregate before treating this as a reproduction. The default extractor/evaluator protocol remains 100 calibration and 400 evaluation identities. The suite stops with a list of missing inputs if required files are absent.

If cached embeddings and detailed metrics are already available elsewhere, run the existing analyses directly:

```bash
python -m src.evaluate_additional --base outputs/defense/mobilefacenet --mode open
python -m src.evaluate_additional --base outputs/defense/mobilefacenet --mode ci
python -m src.evaluate_additional --base outputs/defense/mobilefacenet --mode errors
python -m src.evaluate_additional --base outputs/defense/mobilefacenet --mode quality
python -m src.evaluate_additional --base outputs/defense/mobilefacenet --mode speed --device cpu
```

The CPU speed option applies only to model timing; it does not make embedding extraction CPU-compatible.

| Output in each run | What to use in the defense |
| --- | --- |
| `metrics/metrics.json` | Rank-1/5, macro metrics, AUC, EER, and calibrated verification TAR/FAR |
| `metrics/identity_metrics.csv` | Per-identity precision, recall, F1, and support; keep identities local |
| `additional/open_set_metrics.json` | Actual FPIR and TPIR at calibration targets 1% and 0.1% |
| `additional/confidence_intervals.json` | Rank-1 and macro-F1 intervals conditional on the fixed gallery |
| `additional/identification_successes.png` | Up to eight randomly sampled correct query cases |
| `additional/identification_failures.png` | Up to eight randomly sampled incorrect query cases |
| `additional/error_cases.json` | Sample-selection method, cases, and total success/failure counts |
| `additional/per_identity_recall.png` | Distribution of recall across identities |
| `additional/quality_metrics.json` | Descriptive associations of brightness/sharpness with accuracy |
| `additional/speed_metrics.json` | Device-labelled model-only latency, parameters, and memory |

Each contact-sheet row shows the query, one true gallery photo, and one predicted gallery photo. The model actually compares against the average of five references. The example photo is not the prototype itself. Inspect examples for pose, blur, occlusion, or alignment problems, but do not infer causal failure mechanisms from a few images. The exported samples are deterministic within categories, not a population-wide random sample. Review permissions before placing faces in slides.

Open-set evaluation enrolls half the evaluation identities and uses the rest as unknowns. Threshold calibration uses the separate calibration identities against that same gallery. For the historical 400-identity cohort this preserves the 200-enrolled/200-unknown design. FPIR is per unknown gallery search; it is not pairwise verification FAR.

Confidence intervals resample identities as clusters. The macro-F1 interval averages existing per-identity F1 values; it does not rerun gallery search or recompute predictions for every bootstrap sample. Neither interval includes retraining or gallery-selection uncertainty. Quality bins are set using calibration images, not evaluation images.

## 4. Reserve a fresh cohort before looking at final results

Obtain authorized, already aligned images of identities not used in training or development. Use consistent identity IDs across sources; different names for the same person defeat name-based exclusions. Keep enrollment/testing sessions separate where possible. At least six JPEG images per identity are required, with at least two calibration and ten evaluation identities. A much larger cohort is preferable for estimating small error rates.

```bash
python -m src.data.reserve_cohort --root data/aligned/fresh --exposed-root data/aligned/test --train-metadata data/splits/mobilefacenet/metadata.json --calibration-identities 100 --output data/splits/fresh_cohort.json
python -m src.defense_experiments --stage evaluate --cohort data/splits/fresh_cohort.json --output-root outputs/fresh --execute
```

Reservation excludes every identity in the supplied training metadata and exposed-image root, freezes the partition, hashes selected image contents, and refuses to overwrite an existing cohort JSON. Use the exposed root as a union of **all** identities previously inspected, not only the official test cohort if other sources were used. Its identity directories can serve as an exclusion registry; no photos are needed in that registry.

Extraction verifies the frozen content hash and training-identity exclusion before inference. All comparison runs must reuse the exact same cohort file. Once evaluation results are inspected, do not tune against them and continue calling them untouched. The mechanism prevents accidental inclusion or modification; it cannot establish that the team never previously viewed an identity. It does not replace near-duplicate, alias, or session auditing.

## 5. Build the aggregate report and presentation

```bash
python -m src.defense_report --run mobilefacenet=outputs/defense/mobilefacenet --run resnet18=outputs/defense/resnet18 --run no_margin_warmup=outputs/defense/no_margin_warmup --output reports/defense_results.md
```

The report rejects different manifest hashes, cohort/content hashes, identity partitions, or galleries. Where saved training configurations are available, it also rejects differences in controlled data and budget fields. Additional results must match the extraction signature. Legacy artifacts without training settings are explicitly marked as unverified for training-budget comparability. Do not combine unrelated old outputs into a run directory. Additional analyses share a source-signature file, so keep each run directory tied to exactly one extraction.

Use the four evidence slides appended to [PROJECT_DEFENSE.md](../PROJECT_DEFENSE.md): comparison, unknown rejection, failure analysis, and research conclusions. Replace pending cells only with results from the report. Show confidence intervals next to Rank-1 rather than hiding them in an appendix.

## 6. Tracking scope

The deliverable is titled **Face detection and recognition**. Tracking, landmark estimation from detector crops, temporal identity confirmation, annotated-video export, and target-hardware deployment remain future work. This change does not add a nominal tracker and present it as evaluated. If tracking becomes a required milestone, it needs reviewable source, consented annotated videos, ID switches/IDF1, track-level identity accuracy, and complete-pipeline FPS. Model-only timing must not be relabelled video FPS.

## 7. Verification

```bash
python -m unittest discover -s tests -v
```

Tests cover matched ablation commands, cohort exclusions and changed images, report rejection of incompatible runs, normalized embeddings and backpropagation for both backbones, extraction validation, unique pairs, conservative tied thresholds, fresh-cohort open-set evaluation, bootstrap output, and generated error sheets. They use synthetic images/embeddings and require no dataset access or pretrained download. They establish software behavior, not recognition quality.
