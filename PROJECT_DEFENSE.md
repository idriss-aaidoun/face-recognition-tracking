# Project Defense: Face Detection and Recognition

## Presentation guide

**Subtitle:** YOLO11n detection and MobileFaceNet embeddings trained with ArcFace  
**Presenter(s):** [Add names]  
**Institution / supervisor:** [Add details]  
**Defense date:** [Add date]

This document is a slide-ready defense based on the repository reviewed on December 4, 2026. Each numbered section is one proposed slide. Copy the **Slide content** into PowerPoint and place **Speaker notes** in the notes pane. The main sequence targets approximately 18-22 minutes; appendices are backup material for questions. Figures use paths relative to this document.

**Experiment update:** The repository now includes a ResNet18 baseline, a matched margin-warmup ablation workflow, cohort reservation, error contact sheets, tests, and an aggregate report generator. These additions have not produced new real-dataset measurements. [Experiment status](reports/defense_results.md) and [execution instructions](docs/DEFENSE_EXPERIMENTS.md) distinguish pending work from the original saved results. Four supplementary evidence slides below are ready to populate after the runs complete.

**Central claim:** The project implements and reports separate evaluations of a face detector and a trained face embedding model. Its strongest recognition result is **94.71% closed-set Rank-1 identification across 400 identities and 132,438 query images**. It does not establish a completed video tracking or deployed real-time system.

Evidence labels used below:

- **Recorded result:** present in saved metrics, training history, or notebook narrative; not recomputed during this review.
- **Implemented:** supported by source code, without implying a saved successful run.
- **Proposed:** an extension or a requirement without demonstrated completion.

---

## Slide 1 - Title and contribution

**Slide content**

- Face detection and recognition using deep learning.
- YOLO11n: locate faces in images.
- MobileFaceNet + ArcFace: learn compact identity embeddings.
- Separate detection, identification, and verification experiments.

**Speaker notes**

Our work addresses two different questions: where a face is located, and whether its visual representation matches a person or another face. We implement a recognition network and its training pipeline, alongside a detector training and validation notebook. The repository name includes tracking, but the evaluated deliverable is currently detection and recognition.

**Suggested visual:** Two branches labelled “face location” and “identity similarity.”

**Evidence:** [README](README.md), [model](src/models/mobilefacenet.py), [detection notebook](notebooks/face_detection.ipynb).

---

## Slide 2 - Problem and research question

**Slide content**

- Faces vary with pose, lighting, crop, blur, and occlusion.
- A detector predicts face bounding boxes.
- An embedding model maps different images into an identity representation.
- Research question: how well does our trained representation identify and verify identities absent from its training classes?

**Speaker notes**

A face detector alone cannot tell us who appears in an image. A fixed classifier can identify its training classes, but enrolling a new person would normally require changing that classifier. Our recognition evaluation instead uses embeddings and gallery matching. This allows us to test identities that were not training classes. This is generalization beyond the training identities, with the development-exposure qualification discussed later.

---

## Slide 3 - Original proposal and delivered scope

**Slide content**

| Area | Original proposal | Repository evidence |
| --- | --- | --- |
| Recognition | Scratch CNN versus pretrained ResNet18 | MobileFaceNet results; ResNet18 + ArcFace workflow added, comparison pending |
| Recognition dataset | CelebA candidate | VGGFace2 |
| Detection | SCRFD integration | YOLO11n training and evaluation on WIDER FACE |
| Video | ByteTrack, temporal identity confirmation | Future work; no reviewable tracking source or metrics |
| Application | Upload, annotated exports, optional webcam | No complete application source present |

**Speaker notes**

The implementation evolved from the initial specification toward face embeddings and a lightweight recognition architecture. The original document already allowed prioritizing an evaluated classifier before tracking. However, that fallback does not mean every original acceptance criterion was met: the two-baseline comparison, tracking, and application remain gaps. The saved files do not establish why each design change was made, so we should explain actual team decisions verbally without inventing an experiment history.

**Evidence:** [original specification](face_recognition_tracking_project_specification.pdf), [README](README.md), source inventory in Appendix E.

---

## Slide 4 - Experimental architecture

**Slide content**

```text
Detection experiment
WIDER FACE images + boxes
  -> YOLO label conversion -> YOLO11n -> bounding boxes -> detection mAP

Recognition experiment
VGGFace2 images + supplied landmarks
  -> five-point alignment -> 112 x 112 RGB input
  -> MobileFaceNet -> normalized 128D embedding
       | training: ArcFace head + cross-entropy
       | evaluation: cosine similarity -> verification / gallery identification
```

**Speaker notes**

These are separate experiments. Recognition uses dataset landmarks and aligned face crops; the reported recognition scores were not measured on crops generated by YOLO11n. Connecting the modules would require a compatible landmark/alignment stage and a new evaluation of the combined pipeline. The current detector predicts boxes, not the five landmarks consumed by the recognition preparation code.

**Suggested visual:** Recreate this diagram with two horizontal lanes and no connecting arrow between evaluated branches.

---

## Slide 5 - Datasets and their roles

**Slide content**

| Dataset / split | Size documented in repository | Role |
| --- | --- | --- |
| WIDER FACE training | 12,880 images | Detector training |
| WIDER FACE validation | 3,226 images; 39,696 converted face annotations | Detector evaluation |
| VGGFace2 training | Expected 3,141,890 images; 8,631 identities | Recognition training and internal validation |
| VGGFace2 test | Expected 169,396 images; 500 identities | Calibration and final recognition evaluation |

**Speaker notes**

WIDER FACE provides bounding boxes for learning localization. VGGFace2 supplies identity labels and landmarks for recognition. The VGGFace2 counts are expectations enforced or documented by the code; the full archives and generated manifests are not included in this checkout. We should avoid presenting them as a fresh local inventory. The detector notebook checks the image and label-file counts before training.

**Evidence:** [verification script](src/data/verify.py), [extractor](src/extract_test_embeddings.py), [metrics](reports/metrics.json), [detection notebook](notebooks/face_detection.ipynb).

---

## Slide 6 - Data exploration and its limits

**Slide content**

- Recorded development pilot: 1,000 randomly sampled test images, seed 42.
- Notebook reports 1,000 readable images and no exact pixel duplicates within that sample.
- 221 sampled images had a side below 128 pixels.
- Visual examples showed variation in pose, lighting, and crop.
- Sample checks do not establish full-dataset quality or absence of near duplicates.

**Speaker notes**

The exploration tools count identities, check file-list completeness, inspect dimensions and brightness, and hash decoded pixels for exact duplicates. The pilot findings are recorded in notebook text; its generated reports are absent here. A crucial qualification is that this pilot inspected official test identities during development. Their labels remain disjoint from training classes, but we cannot describe the entire test cohort as untouched by development. A stronger future confirmation would use a newly reserved cohort.

**Evidence:** [exploration notebook](notebooks/01_data_exploration.ipynb), [image audit code](src/data/explore_images.py).

---

## Slide 7 - Recognition preprocessing

**Slide content**

1. Read the five supplied facial landmarks.
2. Fit translation, rotation, and uniform scale using SVD, without reflection.
3. Warp to a 224 x 224 aligned image.
4. Resize to 112 x 112 RGB for the model.
5. Normalize pixels as `(pixel - 127.5) / 128`.

- Training augmentation: random horizontal flip, probability 0.5.

**Speaker notes**

Alignment puts corresponding facial features in comparable positions. The network can then focus on identity differences rather than large geometric shifts. The script checks degenerate or non-finite landmarks, logs failed images, records the preprocessing recipe, and writes completed images through temporary files. Alignment quality still depends on the supplied landmarks. For evaluation, the transform contains no random augmentation.

**Evidence:** [alignment](src/data/prepare.py), [transforms](src/data/face_dataset.py).

---

## Slide 8 - Partitioning and leakage controls

**Slide content**

```text
8,631 training identities
  -> approximately 90% images for training
  -> approximately 10% images for validation, same identities

500 test identities, disjoint from training identities
  -> 100 identities for verification threshold calibration
  -> 400 identities for final verification and identification
```

- Split generation and calibration partition use seed 42.
- Extractor explicitly checks training/test identity overlap.
- Gallery and query images are disjoint.

**Speaker notes**

Internal validation measures classification on new images of training identities. Final recognition evaluates embeddings on different identities. These are different claims. The per-identity validation fraction is rounded and bounded to leave images in both partitions, so it is approximately 90/10. Identity separation and image-path separation do not rule out near-duplicate content or correlated recording sessions. The pilot-development exposure remains a separate limitation.

**Evidence:** [split generation](src/data/make_splits.py), [extractor](src/extract_test_embeddings.py), [evaluation](src/evaluate_embeddings.py).

---

## Slide 9 - Why MobileFaceNet?

**Slide content**

- Implemented in PyTorch and initialized without pretrained recognition weights.
- Depthwise convolutions reduce convolution cost relative to dense equivalents.
- Bottleneck blocks use residual connections when dimensions permit.
- Batch normalization and PReLU activations.
- Global depthwise convolution produces a 128D, L2-normalized embedding.

**Speaker notes**

The architecture is based on MobileFaceNets and is intended to provide a compact face representation. Its output is a feature vector rather than an identity name. The ArcFace classifier is attached for training and removed from the evaluation path. We selected a design suitable for later efficiency experiments, but architectural compactness alone does not demonstrate real-time or Jetson performance. There is no saved speed benchmark in the repository.

**Evidence:** [MobileFaceNet implementation](src/models/mobilefacenet.py).

---

## Slide 10 - ArcFace: learning angular separation

**Slide content**

- Normalize embeddings and class weights.
- Measure their cosine similarity.
- Apply an angular margin to the correct class during training.
- Target margin: **0.5 radians**; logit scale: **64**.
- Optimize cross-entropy over **8,631 training classes**.

**Core equation**

`target logit = s * cos(theta_y + m)`

`other logits = s * cos(theta_j)`

**Speaker notes**

ArcFace makes the correct identity require a stronger angular match. It encourages embeddings of the same identity to cluster and different identities to separate. The implementation uses a correction branch at large angles and numerical clamping, so the equation summarizes the main objective rather than every implementation detail. At inference, cosine similarity between normalized embeddings is enough; we do not need the training-class head.

**Evidence:** [ArcFace head](src/models/arcface.py), [saved configuration](configs/mobilefacenet_arcface_long_warmup.json).

---

## Slide 11 - Training configuration and reliability

**Slide content**

| Setting | Value |
| --- | --- |
| Epochs / batch size | 20 / 128 |
| Optimizer in current trainer | SGD; momentum 0.9; weight decay 0.00004 |
| Base learning rate | 0.02 |
| Learning-rate warmup | 1,000 steps, followed by cosine decay |
| Margin warmup | 22,092 steps toward 0.5 radians |
| Recorded steps | 22,092 per epoch; 441,840 total |
| Precision / stabilization | CUDA mixed precision; gradient clipping at norm 5 |

**Speaker notes**

The learning rate and angular margin have separate warmup schedules. The margin is introduced gradually over approximately the first epoch. The trainer saves optimizer, scheduler, mixed-precision scaler, random states, sampler position, and configuration for resuming. It checks split hashes and configuration consistency, uses temporary checkpoint writes, and selects the best checkpoint by validation classification accuracy. These safeguards improve recoverability and traceability. The original launch command and exact training source revision remain unverified, and seeded execution is not a guarantee of bitwise determinism.

**Evidence:** [trainer](src/train_mobileface.py), [configuration](configs/mobilefacenet_arcface_long_warmup.json), [history](reports/mobilefacenet_training_history.json).

---

## Slide 12 - Training behavior

**Slide content**

| Measure | Epoch 1 | Epoch 20 |
| --- | --- | --- |
| Training ArcFace loss | 12.1449 | 7.7474 |
| Validation ArcFace loss | 17.8436 | 8.0273 |
| Validation identity Top-1 | 87.15% | 96.02% |

![MobileFaceNet training and validation losses](reports/figures/mobilefacenet_loss_curves.png)

**Speaker notes**

Validation loss decreases across the recorded run, while validation identity accuracy improves. Training loss rises at epoch two before declining; the scheduled increase in margin changes the difficulty of the objective, so the first two epoch losses are not a fixed-objective comparison. Validation uses the full target margin, while training uses a changing margin during warmup. Later curves show a small gap rather than an obvious sustained divergence, but this does not prove the absence of overfitting. The 96.02% validation result concerns training identities and must not be confused with the final 94.71% gallery identification result.

**Evidence:** [history](reports/mobilefacenet_training_history.json), [validation logic](src/train_mobileface.py).

---

## Slide 13 - Detector training and evaluation

**Slide content**

- Start from pretrained `yolo11n.pt`; adapt to one class: face.
- Convert WIDER FACE boxes to normalized YOLO coordinates.
- Notebook training settings: 50 epochs, 640-pixel input, batch 8.
- AdamW optimizer; initial learning rate 0.002.
- Validation: 3,226 images and 39,696 face annotations.

| Recorded metric | Result |
| --- | --- |
| mAP@0.50 | **67.47%** |
| mAP@0.50:0.95 | **35.70%** |

**Speaker notes**

The conversion clips boxes to image boundaries and discards boxes with no valid area. Validation uses the Ultralytics protocol on converted annotations. The lower score under stricter overlap thresholds indicates sensitivity to localization precision, although the aggregate alone cannot identify which face sizes or conditions cause errors. These values are not official WIDER FACE Easy/Medium/Hard benchmark AP. The notebook supplies reproducible training settings, but its cleared outputs do not independently establish the full historical run.

**Evidence:** [detection notebook](notebooks/face_detection.ipynb), [aggregate metrics](reports/metrics.json).

---

## Slide 14 - Closed-set identification protocol

**Slide content**

- Enroll **400 identities** using **5 images per identity**.
- Average each identity's embeddings and normalize the result.
- Match each remaining query to gallery prototypes by cosine similarity.
- Evaluate **132,438 query images**.
- Every query identity is enrolled; no unknown rejection in this experiment.

**Core equations**

`prototype_k = normalize(mean(5 gallery embeddings for identity k))`

`predicted identity = argmax_k(query_embedding dot prototype_k)`

**Speaker notes**

The gallery contains 2,000 reference images, summarized as 400 prototypes. Query images never serve as gallery images in this evaluation. Averaging provides a simple multi-image reference without additional training. Rank-1 asks whether the best match is correct; Rank-5 asks whether the true identity appears among the five highest-scoring candidates. Neither measure establishes whether an unknown person would be rejected.

**Evidence:** `identify` in [evaluation code](src/evaluate_embeddings.py).

---

## Slide 15 - Identification results

**Slide content**

| Recorded metric | Result |
| --- | --- |
| Rank-1 identification | **94.71%** |
| Rank-5 identification | **97.32%** |
| Gallery | 400 identities; 5 reference images each |
| Queries | 132,438 images |

- Supports identity retrieval beyond the training classes under this custom protocol.
- Does not measure end-to-end video recognition.

**Speaker notes**

The correct person is the first candidate in approximately 94.7% of query images. Rank-5 is higher because it allows a shortlist. This is the project's clearest recognition result, but it is conditional on a fixed gallery and a known-person query population. The query-weighted aggregate can hide weaker identities. The evaluator can generate per-identity metrics and a confusion matrix, but those detailed outputs are not present in the saved report, so we do not quote a macro-F1 or confidence interval.

**Suggested visual:** Two bars labelled Rank-1 and Rank-5, with a footnote stating the closed-set protocol.

**Evidence:** [aggregate metrics](reports/metrics.json).

---

## Slide 16 - Verification protocol and threshold calibration

**Slide content**

- Question: do two face images show the same person?
- Score: cosine similarity between normalized embeddings.
- Accept a pair when `similarity >= threshold`.
- Calibrate thresholds using 100 separate identities.
- Evaluate verification on the other 400 identities.

| Sampling setting in evaluator | Calibration | Final evaluation |
| --- | --- | --- |
| Same-person pairs | Up to 100 per identity | Up to 100 per identity |
| Different-person pairs | 100,000 | 200,000 |
| Target calibration FAR | 1% and 0.1% | Apply fixed calibration thresholds |

**Speaker notes**

False acceptance means accepting two different people as the same. False rejection means rejecting a genuine pair. The threshold is chosen from calibration negatives, with conservative handling of tied scores. A calibration FAR target is not a guarantee of the same final FAR. The public aggregate contains AUC and approximate EER, but not saved threshold values or TAR at the requested operating points. Those numbers must be regenerated or recovered before being added to a presentation. Pairs are unique, but shared images make them statistically dependent.

**Evidence:** `make_pairs`, `far_threshold`, and `operating_metrics` in [evaluation code](src/evaluate_embeddings.py).

---

## Slide 17 - Verification results and score overlap

**Slide content**

- ROC AUC: **0.9789**.
- Approximate equal error rate: **6.36%**.
- Same-person scores generally exceed different-person scores.
- Overlap creates an unavoidable threshold tradeoff for this model and protocol.

![Verification ROC](reports/figures/verification_roc.png)

![Same-person and different-person score distributions](reports/figures/similarity_distributions.png)

**Speaker notes**

The ROC shows true acceptance against false acceptance as the threshold varies. AUC summarizes ranking quality across thresholds; it is not “97.89% recognition accuracy.” Approximate EER summarizes the region where false acceptance and false rejection are similar. The evaluator estimates it at the nearest sampled ROC point, rather than an exact interpolated crossing. EER is descriptive and is not a deployment threshold. In PowerPoint, place the ROC and distribution plots side by side or split this into two slides if labels become small.

**Evidence:** [metrics](reports/metrics.json), [evaluation code](src/evaluate_embeddings.py).

---

## Slide 18 - Additional evaluation already implemented

**Slide content**

| Capability | Implemented approach | Saved result available here? |
| --- | --- | --- |
| Open-set search | 200 enrolled and 200 unknown evaluation identities | No |
| Unknown threshold calibration | 100 calibration identities queried against the gallery | No |
| Uncertainty | 2,000 identity-cluster bootstrap resamples | No |
| Quality analysis | Accuracy grouped by sharpness and brightness | No |
| Inference benchmark | Batch 1; 50 warmup and 500 timed iterations | No |

**Speaker notes**

The additional evaluation script extends the core protocol without changing model weights. Open-set search measures per-search false positive identification rate, which differs from pairwise verification FAR. The bootstrap is conditional on existing gallery predictions and does not include retraining uncertainty. The speed benchmark times the recognition forward pass on a resident input; it excludes detection, alignment, data transfer, and gallery search. Code availability is not evidence that these experiments completed, so we present them as implemented capabilities rather than achieved results.

**Evidence:** [additional evaluation](src/evaluate_additional.py).

---

## Slide 19 - Limitations and responsible use

**Slide content**

- Detection and recognition have not been evaluated as a connected pipeline.
- No reported tracking, integrated FPS, Jetson, or temporal identity metrics.
- No controlled ResNet18 comparison, ablations, or repeated-seed results.
- Development pilot inspected test identities; near-duplicate/session leakage remains unverified.
- No reported demographic subgroup or spoofing evaluation.
- Any participant enrollment should use consent and controlled access to photos and embeddings.

**Speaker notes**

The limitations define what the evidence supports. A strong closed-set result does not demonstrate reliable unknown rejection or suitability for consequential access decisions. Local participant photos exist, but their presence does not establish consent, a working enrollment application, or a valid evaluation. The ignore rules help keep datasets and individual predictions out of Git; they do not encrypt or otherwise secure files on disk. A deployment would need tested deletion, access control, and a documented consent process.

---

## Slide 20 - Next milestones and closing statement

**Slide content**

1. Complete missing open-set and uncertainty reports.
2. Confirm generalization on a newly reserved identity cohort.
3. Connect detection, landmark estimation, alignment, and recognition.
4. Add tracking and evaluate annotated, consented videos.
5. Benchmark the complete pipeline on target hardware.

**Closing statement**

“We implemented a trainable face embedding pipeline and recorded 94.71% closed-set Rank-1 identification, alongside 67.47% detector mAP@0.50. These results establish a foundation for an integrated system, whose tracking, unknown rejection, and deployment performance still require validation.”

**Speaker notes**

Our contribution combines model implementation, training stability measures, reproducible partitioning, and task-specific evaluation. The evidence supports useful face representations and a separately evaluated detector. The next step is to measure what happens when those components operate together under realistic image and video conditions.

---

## Supplementary evidence slide A - Controlled comparison

**Slide content**

| Experiment | Rank-1 and 95% interval | Macro-F1 | AUC / EER | Model-only latency |
| --- | --- | --- | --- | --- |
| MobileFaceNet + ArcFace, margin warmup | Pending matched run | Pending | Pending | Pending |
| ImageNet ResNet18 + ArcFace, margin warmup | Pending | Pending | Pending | Pending |
| MobileFaceNet + ArcFace, no margin warmup | Pending | Pending | Pending | Pending |

- Same training manifests, seed, epochs, batch size, objective, and evaluation gallery.
- ResNet18 differs in both architecture and pretraining.
- Confidence intervals describe the fixed-gallery evaluation, not training variance.

**Speaker notes**

Populate this table from [the generated report](reports/defense_results.md) after execution. The historical 94.71% Rank-1 is not automatically a matched reproduction. The baseline uses the common 112-pixel face transform and full fine-tuning, rather than a softmax-only ImageNet inference setup. The ablation isolates margin warmup. If shared training settings change, rerun both sides before claiming a controlled comparison.

---

## Supplementary evidence slide B - Unknown-person rejection

**Slide content**

| Calibration FPIR target | Final FPIR | Final TPIR Rank-1 |
| --- | --- | --- |
| 1% | Pending | Pending |
| 0.1% | Pending | Pending |

- Enroll half the evaluation identities; keep the other half unknown.
- Calibrate against the same gallery using separate identities.
- TPIR requires acceptance and the correct identity.
- Report gallery size and number of unknown query images with the results.

**Speaker notes**

Use the real `open_set_metrics.json` results, not pairwise verification FAR. A calibration target is not a guaranteed final error rate. A small cohort can provide very coarse evidence at a 0.1% target. If using the historical cohort, acknowledge its prior development exposure; a newly reserved cohort supports a stronger confirmation.

---

## Supplementary evidence slide C - What fails, and for whom?

**Slide content**

- Show permitted examples from generated success and failure contact sheets.
- Each row: query, true gallery reference, predicted gallery reference.
- Show the distribution of recall across identities beside the average.
- Separate visible observations from unproven explanations of errors.

**Speaker notes**

The error exporter samples up to eight cases per category with seed 42. Reference images illustrate gallery membership; inference uses an averaged prototype. Discuss visible blur, pose, crop, or occlusion only when supported by the displayed image. Add quality-group measurements if available, noting that correlations do not prove causes. Generated sheets contain biometric data and stay in ignored local outputs until reviewed for sharing.

---

## Supplementary evidence slide D - What did the experiments establish?

**Slide content**

- Comparative value: pending baseline and ablation results.
- Unknown rejection: pending measured FPIR and TPIR.
- Uncertainty: pending identity-cluster confidence intervals.
- Generalization confirmation: pending newly reserved cohort.
- Tracking and end-to-end video performance remain separate future milestones.

**Speaker notes**

Replace each pending item with a bounded conclusion after obtaining its evidence. If the baseline wins, report it and discuss the accuracy/cost tradeoff. If warmup has no measurable benefit, say so. If open-set performance is poor, explain why a closed-set score did not predict rejection reliability. The scientific value is in the controlled answer, not in every experiment favouring the selected model.

---

## Appendix A - Likely jury questions and prepared answers

### 1. What did you train yourselves?

The recognition implementation initializes MobileFaceNet without pretrained recognition weights and trains it with an ArcFace classification head. The detector notebook starts from pretrained YOLO11n weights and fine-tunes for one face class. We did not invent either model family, and we did not train the detector from random initialization.

### 2. Why use embeddings instead of the training classifier at inference?

The classifier head has weights for the 8,631 training identities. Embeddings allow a new gallery identity to be represented by reference photos without changing that head. Final evaluation uses cosine similarity and gallery prototypes; the training head is not used.

### 3. Does 94.71% mean the system recognizes anyone?

No. It is Rank-1 over 132,438 query images whose true identities are among 400 enrolled gallery identities. Recognition of unenrolled people, unknown rejection, and video identity stability are different experiments.

### 4. Why is validation accuracy 96.02%, while final Rank-1 is 94.71%?

Internal validation classifies new images of training identities against learned class weights. Final identification matches different identities against five-image gallery prototypes. The identity sets and decision rules differ, so the values cannot be interpreted as the same metric before and after deployment.

### 5. Why does training loss increase after the first epoch?

The angular margin grows during the first epoch, changing the objective's difficulty. Validation uses the full margin. That schedule offers an explanation for the early loss behavior, but proving warmup's benefit would require a controlled comparison with and without it. Such an ablation is not saved here.

### 6. What do the ROC AUC and EER tell us?

AUC 0.9789 measures how well genuine and impostor pair scores are ranked across thresholds. Approximate EER 6.36% describes the balance point between the two error rates on this evaluation. Neither specifies the threshold or error rate appropriate for a real deployment.

### 7. How do you avoid selecting thresholds on the final evaluation set?

The extractor partitions the 500 test identities into 100 calibration identities and 400 evaluation identities. The evaluator selects verification thresholds from calibration negatives and applies them unchanged to evaluation pairs. The separate development pilot means the final cohort is not fully untouched by development, despite those threshold controls.

### 8. Did you prove there is no data leakage?

The code checks training/test identity separation and keeps gallery/query images separate. It does not establish complete near-duplicate, session, or content separation. Test images were also explored during development. We therefore qualify the generalization claim and recommend an additional untouched cohort.

### 9. Why not claim an official WIDER FACE benchmark score?

The notebook converts annotations and runs Ultralytics validation. Its mAP metrics do not reproduce the official Easy/Medium/Hard evaluation protocol. The presentation labels the protocol explicitly to avoid an invalid comparison.

### 10. Where is the tracking implementation?

The reviewed source does not contain a complete tracker or its evaluation. The original proposal included ByteTrack, annotated videos, and identity confirmation, but the README places video tracking in future work. A cached webcam bytecode file is present locally; it is not sufficient to establish reviewable application behavior or completion.

### 11. Why did you choose MobileFaceNet rather than ResNet18?

MobileFaceNet provides an architecture designed around compact face embeddings and depthwise operations. That is a design rationale, not an experimentally demonstrated advantage over ResNet18 in this repository. The original controlled comparison remains unfulfilled.

### 12. Can you claim real-time operation or Jetson readiness?

No measured end-to-end latency or Jetson result is saved. The additional script implements model-only timing. Even a fast recognition forward pass would exclude the cost of capture, detection, landmarks, alignment, transfers, matching, and tracking.

### 13. What evidence ties the local model to the reported recognition result?

The SHA-256 of local `checkpoints/mobilefacenet_best.pt` matches the checkpoint hash in `reports/metrics.json`. This confirms file identity with the report's recorded hash, not the correctness of the metrics or the full training history. The documented extraction default expects a different path, so use an explicit checkpoint argument or place a copy at the documented location.

### 14. What would strengthen the scientific evaluation most?

A fresh reserved cohort, near-duplicate/session auditing, saved TAR/FAR and open-set results, multiple gallery samplings, repeated training seeds, a controlled baseline, and an integrated video evaluation. These would answer separate questions about generalization, uncertainty, comparative value, and real-world operation.

---

## Appendix B - Technical backup

### MobileFaceNet stage layout

The implemented input is `N x 3 x 112 x 112`. Stride reductions produce spatial sizes 56, 28, 14, and 7 before the final global depthwise convolution.

| Part | Implemented structure |
| --- | --- |
| Stem | 3 x 3 convolution, 64 channels, stride 2; 3 x 3 depthwise convolution |
| Stage 1 | Expansion 2; output 64; 5 bottlenecks; first stride 2 |
| Stage 2 | Expansion 4; output 128; 1 bottleneck; stride 2 |
| Stage 3 | Expansion 2; output 128; 6 bottlenecks; stride 1 |
| Stage 4 | Expansion 4; output 128; 1 bottleneck; stride 2 |
| Stage 5 | Expansion 2; output 128; 2 bottlenecks; stride 1 |
| Output | 1 x 1 to 512; global 7 x 7 depthwise; linear 1 x 1 to 128; flatten and L2-normalize |

Each bottleneck expands channels, applies a depthwise spatial convolution, and projects to output channels. Residual addition is used only when stride is 1 and input/output channels match.

### Recognition equations

For embedding `f` and class weight `W_j`:

```text
z = f / ||f||_2
w_j = W_j / ||W_j||_2
cos(theta_j) = z dot w_j

L = -log(
    exp(s * cos(theta_y + m)) /
    [exp(s * cos(theta_y + m)) + sum(j != y, exp(s * cos(theta_j)))]
)
```

The implemented head includes a large-angle correction and clamps cosine values for numerical stability.

### Metric glossary

| Metric | Meaning | Qualification |
| --- | --- | --- |
| IoU | Intersection area divided by union area for two boxes | Box overlap, not identity correctness |
| AP / mAP | Area under a detection precision-recall curve / mean over classes | This detector has one class |
| mAP@0.50:0.95 | AP averaged over IoU thresholds 0.50 to 0.95 in steps of 0.05 | More demanding localization criterion |
| Rank-1 | Correct identity has the highest gallery score | Closed-set in the main experiment |
| Rank-5 | Correct identity appears in the five best gallery scores | Shortlist retrieval metric |
| FAR | Different-person pairs incorrectly accepted / all different-person pairs | Pairwise verification error |
| FRR | Same-person pairs incorrectly rejected / all same-person pairs | Equal to 1 minus TAR |
| TAR | Same-person pairs accepted / all same-person pairs | Must be tied to a threshold/FAR |
| ROC AUC | Area under TAR versus FAR curve | Not classification accuracy |
| EER | Region where FAR and FRR are approximately equal | Estimated from sampled evaluation ROC here |
| FPIR | Unenrolled searches incorrectly accepted / all unenrolled searches | Gallery-search error; differs from pair FAR |
| TPIR Rank-1 | Enrolled queries accepted with the correct top identity / all enrolled queries | Acceptance and identity correctness both required |

---

## Appendix C - Reproduction and provenance

These commands reflect the README and source interfaces. They were not executed during preparation of this defense. Training and extraction require CUDA; evaluation of cached embeddings can run on CPU. Dataset access, archives, landmarks, and generated manifests must be supplied separately.

```bash
# Download with authorized access, extract, align all images, and create splits.
python -m src.data.download
python -m src.data.extract --split both
python -m src.data.prepare --split both --limit 0
python -m src.data.make_splits --seed 42

# Reproduce the recorded recognition settings in a new output directory.
python -m src.train_mobileface --epochs 20 --batch-size 128 --lr 0.02 --warmup-steps 1000 --margin-warmup-steps 22092 --margin 0.5 --scale 64 --seed 42 --log-every 1000 --output checkpoints/mobilefacenet_reproduction

# Use the local checkpoint whose hash matches the aggregate report.
python -m src.extract_test_embeddings --checkpoint checkpoints/mobilefacenet_best.pt
python -m src.evaluate_embeddings

# Optional implemented analyses; require cached embeddings and detailed metrics.
python -m src.evaluate_additional --mode all --device cuda
```

Detection reproduction is in [the detection notebook](notebooks/face_detection.ipynb): supply WIDER FACE, convert labels, prepare images and YAML, then train or validate. The documented detector checkpoint path is `checkpoints/yolo11n_wider_face/best.pt`; it is not populated in this checkout. The generic local file `checkpoints/best (1).pt` has not been established as that evaluated detector.

| Provenance item | Recorded / checked value |
| --- | --- |
| Saved recognition architecture | `mobilefacenet_prelu_128` |
| Saved split SHA-256 | `46dc1969226bdb9fd1f98be76603d54e9ef68f01103259ed3b527e6b21c3e704` |
| Reported recognition checkpoint SHA-256 | `efef33e153d0e01586ec11dd12539adc12cee0b2700fa5db9889b1ffb1f9e879` |
| Local matching checkpoint | `checkpoints/mobilefacenet_best.pt`; hash checked during review |
| Other local checkpoint SHA-256 | `e2e1acfe7d53d5ed71b568839535784fa88fa81fba76449250fec0d2091e2582` |
| Training-dataset downloader revision | `ad5f6b5a5f560621fd7efb9b79c956d27d427a08` |

The downloader pins its dataset revision, but the older list-exploration script uses a different dataset mirror and defaults to `main`. Those two access paths should not be described as one fully pinned provenance chain. Dependencies in `requirements.txt` are unpinned. Original hardware, elapsed training time, exact source revision, and historical launch command are not established by the saved configuration/history alone.

---

## Appendix D - What to show during the defense

1. Display the architecture and explain why the experiments are separate.
2. Show the saved loss figure and explain margin warmup before interpreting it.
3. Present the detection metrics with the Ultralytics protocol label.
4. Explain the five-image gallery before showing Rank-1 and Rank-5.
5. Show the ROC and score distributions to explain threshold tradeoffs.
6. Finish with limitations and the next measurable milestones.

This sequence works without a live model run. Only add a live demo after verifying its source, weights, preprocessing, and inputs. Do not promise tracking, unknown rejection, or annotated-video export from the material currently present.

**PowerPoint preparation:** Keep slide bullets brief, move explanations to speaker notes, redraw the architecture with editable shapes, and use the original PNG figures rather than screenshots of this Markdown. The two large plots on Slide 17 can become separate slides. Use the appendices only when needed during questions. Replace title placeholders before presenting.

---

## Appendix E - Repository review coverage and evidence map

The review read all tracked Python, Markdown, configuration, requirements, ignore rules, and notebook text/code; extracted text from all three specification PDF pages; and visually inspected the three saved report figures. It inventoried local artifacts and hashed the two local checkpoints without deserializing them. It did not execute cached bytecode, inspect participant faces, retrain models, or recompute evaluation metrics. Git internals and generated caches are not project evidence.

| Files / area | Role and review finding |
| --- | --- |
| `README.md`, `data.md` | Current task scope, metrics, dataset roles, and reproduction instructions |
| `face_recognition_tracking_project_specification.pdf` | Original proposal and acceptance criteria; differs from implemented scope |
| `requirements.txt`, `.gitignore` | Dependencies and exclusions for local/sensitive/generated artifacts |
| `configs/mobilefacenet_arcface_long_warmup.json` | Saved architecture, hyperparameters, normalization, and split digest |
| `reports/metrics.json` | Aggregate detection, identification, and verification results |
| `reports/mobilefacenet_training_history.json` | Twenty recorded epochs of losses, validation Top-1, and global steps |
| `reports/figures/*.png` | Loss curves, ROC, and score distributions used in this document |
| `notebooks/01_data_exploration.ipynb` | Recorded pilot findings and explicit warning about test identities used for development |
| `notebooks/face_detection.ipynb` | WIDER conversion, dataset checks, YOLO11n training, and validation |
| `src/data/download.py` | Authenticated dataset download at a fixed revision |
| `src/data/extract.py` | Streaming archive extraction using the data filter |
| `src/data/verify.py` | Bounded concurrent file-presence checks against expected counts |
| `src/data/explore.py` | Filename-list inventory and duplicate-line checks |
| `src/data/explore_images.py` | Image inventory, sampled decoding, brightness, and exact-pixel checks |
| `src/data/prepare.py` | Five-point SVD alignment and preprocessing recipe |
| `src/data/make_splits.py` | Per-identity image-disjoint training/validation manifests |
| `src/data/face_dataset.py` | Manifest dataset, resize, normalization, and training flip |
| `src/data/face_dataset_progress.py` | Dataset loader with manifest-read progress |
| `src/models/mobilefacenet.py` | Backbone and normalized 128D embeddings |
| `src/models/arcface.py` | Adjustable-margin ArcFace classification head |
| `src/train_mobileface.py` | Training, validation, warmup, diagnostics, checkpointing, and resume |
| `src/train_mobileface_progress.py` | Progress wrapper delegating to the existing trainer |
| `src/extract_test_embeddings.py` | Identity checks, checkpoint hashing, resumable embedding extraction |
| `src/evaluate_embeddings.py` | Verification calibration, sampled pairs, closed-set identification, and plots |
| `src/evaluate_additional.py` | Open-set, cluster bootstrap, image-quality, and model-only timing analyses |
| `src/utils.py` | Placeholder TODOs; not an implemented shared utility layer |
| `src/__init__.py`, `src/data/__init__.py`, `src/models/__init__.py` | Package markers, with some stale descriptions/TODOs; executable modules establish current behavior |
| `tests/` | Synthetic tests now cover model gradients, protocol checks, reporting, cohort reservation, and visual exports; no real-data benchmark is implied |
| `src/models/recognition.py` | Shared backbone selection; ResNet18 transfer baseline added after the initial review |
| `src/defense_experiments.py`, `src/defense_report.py` | Matched experiment commands and aggregate report generation with compatibility checks |
| `src/data/reserve_cohort.py` | Frozen cohort partition, training/exposed-identity exclusions, and content fingerprint |
| `docs/DEFENSE_EXPERIMENTS.md`, `reports/defense_results.md` | Execution guide and explicit pending/completed experiment status |
| `.gitkeep` files | Empty directory placeholders, with no experimental evidence |
| Local `checkpoints/*.pt` | Two binaries; recognition checkpoint hash matches report; model contents not loaded |
| Local `data/known_people/` | Four folders containing 14 participant photos; not used as presentation imagery or benchmark evidence |
| Local `app/__pycache__/webcam.cpython-312.pyc` | Cached bytecode without corresponding source; insufficient evidence of a complete application |

### Claims to avoid

- “We built and evaluated a complete tracking system.”
- “Our detector achieves official WIDER FACE Easy/Medium/Hard AP.”
- “AUC 0.9789 means 97.89% identification accuracy.”
- “94.71% Rank-1 proves unknown people are rejected.”
- “Test identities were completely untouched during development.”
- “MobileFaceNet outperformed ResNet18 in our experiments.”
- “We achieved real-time Jetson performance.”
- “The whole dataset is duplicate-free, unbiased, or deployment-ready.”

Each claim requires evidence beyond the material currently available. The defense is strongest when it distinguishes the implemented methods, the saved measurements, and the remaining work.
