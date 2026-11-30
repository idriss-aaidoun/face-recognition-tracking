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

## Reproduce detection

From the repository root, create a Python environment, install Jupyter and open the detection notebook.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab
python -m jupyter lab notebooks/face_detection.ipynb
```

Place `WIDER_train/images`, `WIDER_val/images`, and the `wider_face_split` bounding-box annotation files under `data/raw/wider_face/`, or set `WIDER_FACE_ROOT` before starting Jupyter. Run the notebook's setup and preparation cells. They convert boxes to YOLO labels and generate `data/processed/wider_yolo/data.yaml`. Run the training section to start a new YOLO11n run. To evaluate the shared model, place its weights at `checkpoints/yolo11n_wider_face/best.pt` and run the validation section after preparation. A CUDA GPU is recommended.

## Recognition checkpoint

Place the team's evaluated weights from the shared Drive at `checkpoints/mobilefacenet_arcface_long_warmup/best.pt`. Keep checkpoints, datasets, embeddings, and individual predictions out of Git.

Recognition training, extraction, and evaluation commands are pending confirmation against the final server run's saved configuration, history, and source.
