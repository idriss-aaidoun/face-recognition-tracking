# Face detection and recognition

This project evaluates two models separately. YOLO11n locates faces in WIDER FACE images. MobileFaceNet, trained on VGGFace2 with ArcFace, produces 128-dimensional embeddings from aligned face crops for identification and verification.

## Results

| Task | Evaluation | Result |
| --- | --- | --- |
| Detection | WIDER FACE validation converted to YOLO format, 3,226 images and 39,696 face annotations | **67.47% mAP@0.50**, 35.70% mAP@0.50:0.95 |
| Identification | Closed-set gallery with 400 enrolled identities, five gallery images per identity and 132,438 separate query images | **94.71% Rank-1**, 97.32% Rank-5 |
| Verification | Cosine similarity between pairs of aligned faces | 0.9789 ROC AUC, approximately 6.36% equal error rate |

The detection results use the Ultralytics validation protocol. Closed-set identification assumes each query identity is enrolled in the gallery. Recognition used aligned crops independently of the YOLO11n evaluation. Video tracking and Jetson deployment are future work.

See [aggregate metrics](reports/metrics.json), the [verification ROC](reports/figures/verification_roc.png), and the [pair-score distributions](reports/figures/similarity_distributions.png).

## Defense experiments

The [experiment guide](docs/DEFENSE_EXPERIMENTS.md) covers the ResNet18 transfer baseline,
matched margin-warmup ablation, open-set search, confidence intervals, visual errors,
per-identity performance, model-only latency, and reservation of a new identity cohort.
The baseline and ablation reuse the existing trainer and recognition evaluation protocol.
New experiments have **not** been run on the real datasets: aligned images, split metadata,
and cached embeddings are absent from this checkout. See the [experiment status](reports/defense_results.md)
and [slide-ready defense](PROJECT_DEFENSE.md). Pending rows are not measured results.

```bash
# Preview all three training commands without launching training.
python -m src.defense_experiments --stage train
# On a CUDA machine with prepared data, execute them.
python -m src.defense_experiments --stage train --execute
# Extract, evaluate, run additional analyses, and generate the comparison report.
python -m src.defense_experiments --stage evaluate --execute
# Offline checks use generated synthetic images/embeddings, not participant photos.
python -m unittest discover -s tests -v
```

## Reproduce detection

From the repository root, create a Python environment, install Jupyter and open the detection notebook.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab notebooks/face_detection.ipynb
```

Place `WIDER_train/images`, `WIDER_val/images`, and the `wider_face_split` bounding-box annotation files under `data/raw/wider_face/`, or set `WIDER_FACE_ROOT` before starting Jupyter. Run the notebook's setup and preparation cells. They convert boxes to YOLO labels and generate `data/processed/wider_yolo/data.yaml`. Run the training section to start a new YOLO11n run. To evaluate the shared model, place its weights at `checkpoints/yolo11n_wider_face/best.pt` and run the validation section after preparation. A CUDA GPU is recommended.

## Reproduce recognition

Run these commands from the repository root in the same Python environment. Training and embedding extraction require a CUDA-enabled PyTorch installation. Evaluation of existing embeddings runs on the CPU.

### Prepare VGGFace2

With authorized dataset access, sign in locally with `hf auth login` and use the following commands. If you already have the archives, place `vggface2_train.tar.gz` and `vggface2_test.tar.gz` in `data/source/data/` and `bb_landmark.tar.gz` in `data/source/meta/`, then start with extraction.

```bash
python -m src.data.download
python -m src.data.extract --split both
python -m src.data.prepare --split both --limit 0
python -m src.data.make_splits --seed 42
```

The preparation module uses the supplied five-point landmarks to align faces. The split module writes the training and validation manifests and class metadata to `data/splits/mobilefacenet/`.

### Train with the recorded settings

```bash
python -m src.train_mobileface --epochs 20 --batch-size 128 --lr 0.02 --warmup-steps 1000 --margin-warmup-steps 22092 --margin 0.5 --scale 64 --seed 42 --log-every 1000 --output checkpoints/mobilefacenet_reproduction
```

The evaluated checkpoint's [saved configuration](configs/mobilefacenet_arcface_long_warmup.json) matches the trainer's configuration schema. The [training history](reports/mobilefacenet_training_history.json) records 20 epochs and 22,092 steps per epoch. The run diagnostics agree with the recorded learning-rate and margin schedules. The archive contains both `src.train_mobileface` and a progress wrapper that delegates to it. The original launch command and exact source revision could not be verified. See the [training loss curves](reports/figures/mobilefacenet_loss_curves.png).

### Extract and evaluate embeddings

Place the team's evaluated weights from the shared Drive at `checkpoints/mobilefacenet_arcface_long_warmup/best.pt`. Use the training metadata and aligned test split prepared above, then run:

```bash
python -m src.extract_test_embeddings
python -m src.evaluate_embeddings
```

The extractor checks that the 500 test identities are disjoint from the training identities. The evaluation uses 100 test identities for verification threshold calibration and 400 for the final verification and identification metrics. The default local output directory is `outputs/evaluation/mobilefacenet_long_warmup/`. Keep checkpoints, datasets, embeddings, and individual predictions out of Git.
