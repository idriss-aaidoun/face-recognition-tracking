# Project defense: face detection and recognition

Slide outline and speaker notes for a presentation. Numerical results below are retained server measurements, not independently rerun results. See [README.md](README.md) for reproduction commands and the generated evaluation output directories for metric JSON files. Generated JSON files are excluded from Git.

## Slide 1 - Objective

- Detect faces in images using YOLO11n.
- Represent identities using compact MobileFaceNet embeddings.
- Compare training with and without the ArcFace angular margin.

**Speaker notes:** Detection asks where a face is. Recognition asks whether two faces belong to the same person, or which enrolled person matches a face. Our main comparison holds the recognition architecture fixed.

**Visual:** An input image, a face bounding box and a 128-dimensional embedding vector.

## Slide 2 - Delivered scope

| Component | Delivered evidence |
| --- | --- |
| Detection | YOLO training/evaluation notebook; recorded WIDER FACE validation metrics |
| Recognition | MobileFaceNet training, embedding extraction and evaluation |
| Comparison | Two margin settings evaluated with the same recognition protocol |
| Demonstration | Webcam prototype with five-point alignment and enrollment |
| Tracking and deployment | Future work |

**Speaker notes:** The [original specification](face_recognition_tracking_project_specification.pdf) proposed a broader tracking system. Explain the scope change. The webcam connects the modules as a prototype; the reported recognition measurements were obtained separately on aligned dataset crops.

## Slide 3 - Data

| Data | Role |
| --- | --- |
| WIDER FACE | Detector training and validation |
| VGGFace2 training: 8,631 identities, 3,141,890 images | Recognition training with approximately 90/10 train/validation images within each identity |
| VGGFace2 test: 500 identities, 169,396 images | Recognition calibration and evaluation on identities absent from training classes |

**Speaker notes:** Internal validation checks new photos of training identities. Test evaluation checks different identities. These are different questions. The earlier exploration notebook inspected official test data during development, so the final cohort is not fully untouched.

**Visual:** Dataset examples showing pose, lighting and expression variation.

## Slide 4 - Alignment

1. Read the five supplied landmark coordinates: eyes, nose and mouth corners.
2. Match them to a fixed reference template.
3. Fit rotation, uniform scale and translation without reflection.
4. Warp the image to 224 x 224, then resize to 112 x 112 in the model loader.

**Speaker notes:** We transform the whole image, not each feature separately. A least-squares similarity transform places the detected landmarks as close as possible to the reference positions. Training images use supplied VGGFace2 landmarks; the webcam obtains landmarks using YuNet.

**Visual:** Before/after images with five dots and the reference template.

**Code:** [alignment.py](src/data/alignment.py), [prepare.py](src/data/prepare.py).

## Slide 5 - Recognition pipeline

```text
RGB aligned face, 112 x 112
    -> normalize pixels: (pixel - 127.5) / 128
    -> MobileFaceNet
    -> L2-normalized 128D embedding
    -> cosine similarity
    -> same/different decision or gallery search
```

**Speaker notes:** MobileFaceNet uses depthwise convolutions to reduce computation. L2 normalization makes cosine similarity the dot product of two embeddings. At evaluation, we discard the training classification head; new identities can be enrolled using reference images.

## Slide 6 - What ArcFace changes

| Setting | Without angular margin | With angular margin |
| --- | --- | --- |
| Backbone | MobileFaceNet, 128D | MobileFaceNet, 128D |
| Initialization | Random weights | Random weights |
| Training objective | Cross-entropy | Cross-entropy |
| Normalized class logits | 64 cos(theta) | Target class: 64 cos(theta + m) |
| Target margin | 0 | 0.5 radians |
| Margin warmup | None | 22,092 steps |

**Speaker notes:** Both runs use normalized embeddings and class weights. ArcFace changes the target-class logit before cross-entropy, encouraging an angular separation between identities. Removing the margin gives normalized softmax; it does not remove cross-entropy. Neither run starts from the other's trained weights.

**Visual:** A conceptual unit-circle diagram labelled as an illustration, not measured embeddings.

## Slide 7 - Comparison design

- Same dataset split and seed 42.
- Same batch size 128 and 20-epoch budget.
- SGD, initial learning rate 0.02 and 1,000-step learning-rate warmup.
- Same normalization, embedding dimension and evaluation protocol.
- Separate checkpoints, extraction fingerprints and JSON reports.

**Speaker notes:** The tested difference is the angular-margin recipe, including its warmup. This is a single run per setting; repeated training seeds would measure run-to-run uncertainty. The zero-margin report contains its training configuration. The original ArcFace configuration and history are retained; its exact historical source revision is unverified.

**Evidence:** [ArcFace configuration](configs/mobilefacenet_arcface_long_warmup.json); generated training histories and evaluation metrics retain the run settings.

## Slide 8 - Calibration and final evaluation

```text
500 test identities, disjoint from training classes
    -> 100 calibration identities: choose thresholds
    -> 400 evaluation identities: apply frozen thresholds
```

**Speaker notes:** For verification, form same-person and different-person pairs. Choose a cosine threshold on different-person calibration pairs to allow at most the target false acceptance rate, accounting for tied scores. Apply that threshold unchanged to the final pairs. Calibration identities supply both same-person and different-person pairs; they are not all treated as unknown in verification.

Each model has its own thresholds. Evaluation samples 10,000 positive and 100,000 negative calibration pairs, then 40,000 positive and 200,000 negative evaluation pairs. Pairs can share images and are not independent.

**Example:** For the ArcFace model, the 0.1% calibration FAR threshold is approximately **0.3412**. On the final pairs it gives **80.52% TAR** and **0.125% FAR**. A calibration target is not a guaranteed final error rate, and the cosine score is not a probability.

## Slide 9 - Verification results

| Measure | Without margin | With margin |
| --- | ---: | ---: |
| ROC AUC | 0.97790 | 0.97894 |
| Approximate EER | 7.35% | 6.36% |
| TAR at threshold calibrated for 1% FAR | 81.45% | 88.56% |
| Actual FAR at that threshold | 1.134% | 1.096% |
| TAR at threshold calibrated for 0.1% FAR | 65.91% | 80.52% |
| Actual FAR at that threshold | 0.139% | 0.125% |

**Speaker notes:** TAR is the fraction of genuine pairs accepted. FAR is the fraction of different-person pairs incorrectly accepted. AUC summarizes ranking across thresholds. EER is the approximate point where false acceptance and false rejection are equal; it is descriptive, not our deployment threshold. The margin model shows a larger advantage at strict operating points than the small AUC change alone suggests.

**Visual:** TAR comparison at both calibration targets, labelled with actual FAR. Full ROC curves require the saved server pair scores; aggregate JSON alone cannot reconstruct them.

**Evidence:** Each model's generated `metrics/metrics.json`.

## Slide 10 - Closed-set identification

The gallery contains 400 identities and five reference images per identity. The 132,438 query images are separate from the gallery images. Every query identity is enrolled.

| Measure | Without margin | With margin |
| --- | ---: | ---: |
| Rank-1 | 92.77% | 94.71% |
| Rank-5 | 97.18% | 97.32% |
| Macro-F1 | 0.9142 | 0.9353 |
| Rank-1 bootstrap 95% interval | 91.93%-93.57% | 93.96%-95.41% |

**Speaker notes:** Rank-1 means the first proposed identity is correct; Rank-5 means the correct identity appears among the top five. Macro-F1 averages a precision/recall balance across identities. Rank-1 improves by **1.94 percentage points**. These intervals resample identities 2,000 times and condition on the fixed gallery and predictions; they do not capture training-seed or gallery-selection uncertainty or replace a paired comparison test.

**Visual:** Rank-1 bars with confidence intervals.

**Evidence:** Each model's generated `metrics/metrics.json` and `additional/confidence_intervals.json`.

## Slide 11 - Open-set identification

Enroll 200 of the 400 evaluation identities; the other 200 are unknown. Search 64,587 known and 68,851 unknown query images. Use the separate 100 calibration identities as unknown queries against the same fixed gallery to select rejection thresholds.

| Calibration FPIR target | Model | Final FPIR | Correct identity accepted (TPIR) |
| --- | --- | ---: | ---: |
| 1% | Without margin | 1.651% | 73.00% |
| 1% | With margin | 1.400% | 87.75% |
| 0.1% | Without margin | 0.511% | 60.43% |
| 0.1% | With margin | 0.353% | 81.99% |

**Speaker notes:** FPIR counts unknown searches incorrectly accepted as someone in the gallery. TPIR requires both acceptance and the correct first identity. These differ from pairwise verification FAR/TAR. The margin model has higher TPIR and lower actual FPIR at both calibration targets. Both models exceed their calibration FPIR targets on final queries.

**Visual:** TPIR bars grouped by calibration target, with actual FPIR in labels.

**Evidence:** Each model's generated `additional/open_set_metrics.json`.

## Slide 12 - Detector results

- YOLO11n trained for face bounding-box detection.
- Converted WIDER FACE validation: 3,226 images, 39,696 annotations.
- mAP@0.50: **67.47%**.
- mAP@0.50:0.95: **35.70%**.

**Speaker notes:** mAP measures detection precision/recall across confidence thresholds and overlap criteria. The stricter overlap average is lower. These are results on our converted validation labels, not an official WIDER FACE easy/medium/hard benchmark reproduction. The original Kaggle training loss CSV is unavailable locally.

**Visual:** Detection examples with large, small and occluded faces.

**Evidence:** Validation outputs generated by the [detector notebook](notebooks/face_detection.ipynb).

## Slide 13 - Qualitative evidence and demonstration

- Before/after alignment examples.
- Same identities and same photos in both embedding visualizations.
- Correct matches, incorrect matches and rejected faces.
- Webcam demonstration with an enrolled and an unknown person.

**Speaker notes:** The [embedding notebook](notebooks/02_embedding_comparison.ipynb) saves independent t-SNE panels using the same sample and settings. It is an illustration: inter-cluster distances, orientation and cluster sizes are not directly comparable between panels. Inspect error examples before attributing failures to pose, blur or lighting. The webcam's resize and landmark extraction differ from the offline evaluation, and its threshold needs camera-specific calibration.

## Slide 14 - Limitations and responsible use

- One training run per setting and a custom recognition protocol.
- Test-set exploration during development; near-duplicate/session separation unverified.
- Recognition metrics measured independently of detector-generated crops.
- Confidence intervals exclude retraining and gallery-selection uncertainty.
- No measured tracking, full-pipeline latency, fairness or anti-spoofing performance.
- Enrollment photos and embeddings are biometric data; collect with consent, restrict access and allow deletion.

**Speaker notes:** Do not claim official LFW accuracy, production readiness, complete absence of leakage or that 99% unknown rejection alone means good recognition. Strict rejection can also reject genuine users. Explain the tradeoff using TPIR and actual FPIR together.

## Slide 15 - Conclusion and next steps

- The implemented pipeline produces compact 128D face embeddings.
- In this comparison, angular-margin training improves Rank-1 identification and verification at strict thresholds.
- Open-set results show why rejecting unknown identities must be evaluated separately.
- Next: repeated seeds, a fresh confirmation cohort and evaluation of the full camera pipeline.

**Speaker notes:** The strongest supported claim is an improvement for the tested margin recipe under the recorded protocol. More evidence is needed to generalize this result across datasets, training runs and deployment conditions.
