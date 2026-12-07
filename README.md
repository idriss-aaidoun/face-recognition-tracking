# Face detection and recognition

A university project using YOLO11n for face detection and MobileFaceNet for 128-dimensional face embeddings. The recognition experiment compares the same network trained from scratch with and without the ArcFace angular margin.

## Recorded results

| Metric | Without margin | With margin |
| --- | ---: | ---: |
| Closed-set Rank-1 | 92.77% | 94.71% |
| Closed-set Rank-5 | 97.18% | 97.32% |
| Macro-F1 | 0.9142 | 0.9353 |
| Verification ROC AUC | 0.97790 | 0.97894 |
| Approximate verification EER | 7.35% | 6.36% |
| Verification TAR, calibrated at 0.1% FAR | 65.91% | 80.52% |
| Actual verification FAR at that threshold | 0.139% | 0.125% |
| Open-set TPIR, calibrated at 0.1% FPIR | 60.43% | 81.99% |
| Actual open-set FPIR at that threshold | 0.511% | 0.353% |

Detection: **67.47% mAP@0.50**, **35.70% mAP@0.50:0.95** on the converted WIDER FACE validation set (3,226 images, 39,696 annotations).

These are recorded single-run results, not measurements rerun by cloning this repository. Recognition was evaluated on aligned VGGFace2 crops independently of the detector. The webcam is a prototype; tracking and deployment are future work.

## Repository guide

- [PROJECT_DEFENSE.md](PROJECT_DEFENSE.md): slide outline, speaker notes and limitations.
- `src/data/`: download, extract, inspect, align and split VGGFace2.
- `src/models/`: MobileFaceNet and its ArcFace classification head.
- `src/train_mobileface.py`: one trainer for both margin settings, with checkpoint resume and JSON history.
- `src/extract_test_embeddings.py`: resumable extraction with checkpoint and image-manifest fingerprints.
- `src/evaluate_embeddings.py`: verification and closed-set identification.
- `src/evaluate_additional.py`: open-set identification, bootstrap intervals, error examples, quality and model timing.
- `notebooks/`: data exploration, YOLO training/evaluation and embedding visualization.
- `app/webcam2.py`: webcam detection, alignment, recognition and enrollment.
- `reports/figures/`: selected figures for the defense. Generated metric and history JSON files are ignored; evaluation writes them under the selected output directory.
- `tests/`: focused checks for evaluation correctness, checkpoint loading and matched embedding plots.

Datasets, weights, embeddings, individual predictions and enrollment photos are excluded from Git. Generated outputs belong under `outputs/`. Metric JSON files can be regenerated with the evaluation commands below, using the original datasets, checkpoints and cached embeddings. Training histories are produced during training. Existing local JSON copies have been moved to `outputs/reports/`, which is ignored.

## Environment

Use Python 3.12 or newer and run commands from the repository root. Training and extraction default to CUDA; install a CUDA-enabled PyTorch build for full runs. Both commands also accept `--device cpu` for small reproducibility checks. Cached-embedding evaluation runs on CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1`.

`requirements.txt` covers data preparation, recognition training, evaluation, tests and notebooks. It uses `opencv-python-headless` so a Linux container does not require `libGL.so.1`. If regular OpenCV is already installed on the server, replace it before installing requirements:

```bash
python -m pip uninstall -y opencv-python opencv-contrib-python
python -m pip install -r requirements.txt
```

Keep the server's working CUDA-enabled PyTorch/torchvision installation; the requirements specify minimum versions rather than forcing a replacement. For YOLO training or a webcam on a graphical desktop, install the core requirements first, then switch OpenCV builds:

```bash
python -m pip uninstall -y opencv-python-headless opencv-contrib-python-headless
python -m pip install -r requirements-desktop.txt
```

The OpenCV builds share the `cv2` module and must not coexist. The desktop dependencies include Ultralytics, which requires regular OpenCV. Use a separate desktop environment if the server must remain headless.

## Prepare VGGFace2

Use authorized dataset access and authenticate with `hf auth login`, then:

```bash
python -m src.data.download
python -m src.data.extract --split both
python -m src.data.verify --split both
python -m src.data.prepare --split both --limit 0
python -m src.data.make_splits --seed 42
```

For existing archives, place `vggface2_train.tar.gz` and `vggface2_test.tar.gz` in `data/source/data/`, and `bb_landmark.tar.gz` in `data/source/meta/`; skip the download command. Alignment uses the supplied five landmarks to fit rotation, uniform scale and translation, writes 224 x 224 crops, then the training loader resizes to 112 x 112. Splits are approximately 90/10 within each training identity.

For exploration, open `notebooks/01_data_exploration.ipynb`. Its default audit reads `data/raw/test` and compares it with `data/source/meta/test_list.txt`, matching the download/extraction commands above. To explore training data, call `explore(root="data/raw/train", list_path="data/source/meta/train_list.txt")` in its audit cell. The notebook records the earlier test-set development pilot. `python -m src.data.explore` summarizes the same locally downloaded filename lists without a second download source.

## Train the two recognition models

Both runs start with random weights and use the same split, seed and 20-epoch budget. Cross-entropy is used in both cases. Setting the margin to zero gives scaled normalized softmax, not an unconstrained linear classifier.

```bash
# ArcFace margin, with the recorded warmup schedule
python -m src.train_mobileface --epochs 20 --batch-size 128 --lr 0.02 --warmup-steps 1000 --margin 0.5 --margin-warmup-steps 22092 --scale 64 --seed 42 --output checkpoints/mobilefacenet_arcface_long_warmup

# Same backbone and budget without the angular margin
python -m src.train_mobileface --epochs 20 --batch-size 128 --lr 0.02 --warmup-steps 1000 --margin 0 --margin-warmup-steps 0 --scale 64 --seed 42 --output checkpoints/mobilefacenet_no_arcface
```

Use a new output directory for a new run. To resume, repeat the same arguments and append `--resume <output-directory>/last.pt`. The trainer saves `best.pt`, `last.pt`, `history.json`, `loss_curves.png`, configuration and run diagnostics. The original ArcFace configuration is retained under `configs/`; its exact historical source revision is unverified. The zero-margin training history has not been copied into this repository.

## Evaluate either recognition model

Choose the checkpoint and a separate output directory for each model:

```bash
python -m src.extract_test_embeddings --checkpoint checkpoints/mobilefacenet_no_arcface/best.pt --root data/aligned/test --train-metadata data/splits/mobilefacenet/metadata.json --output outputs/defense/mobilefacenet_no_arcface
python -m src.evaluate_embeddings --embeddings outputs/defense/mobilefacenet_no_arcface/test_embeddings.pt --output outputs/defense/mobilefacenet_no_arcface/metrics
python -m src.evaluate_additional --base outputs/defense/mobilefacenet_no_arcface --mode open
python -m src.evaluate_additional --base outputs/defense/mobilefacenet_no_arcface --mode ci
python -m src.evaluate_additional --base outputs/defense/mobilefacenet_no_arcface --mode errors
```

Replace the checkpoint and output paths with the ArcFace paths to evaluate that model. On the existing server, pass the absolute paths to the data and split metadata in `~/aymane/face-recognition/`.

The 500 test identities are separate from training classes. Of these, 100 calibrate thresholds and 400 provide final verification and closed-set results. Open-set search enrolls half of the 400 identities and treats the other half as unknown. Each model calibrates its own thresholds. Calibration targets are not guaranteed final error rates.

The embedding comparison notebook, `notebooks/02_embedding_comparison.ipynb`, plots the same 10 evaluation identities and 30 photos per identity from each cached extraction. Edit `FILES` and `OUTPUT` for your paths. It saves PNG, SVG and JSON. Its independent t-SNE panels illustrate local clusters; distances, orientation and cluster sizes are not directly comparable between panels.

## Detector notebook

Install `requirements-desktop.txt` as described above, then open `notebooks/face_detection.ipynb`. Put `WIDER_train/images`, `WIDER_val/images` and the `wider_face_split` annotation files under `data/raw/wider_face/`, or set `WIDER_FACE_ROOT`. The notebook converts boxes to YOLO labels, trains YOLO11n and evaluates a checkpoint at `checkpoints/yolo11n_wider_face/best.pt`.

The notebook is a reproduction workflow. The original detector was trained on Kaggle; its original per-epoch CSV and loss curves are not present here.

## Webcam prototype

Run on a computer with a camera and graphical desktop:

```bash
python -m app.webcam2 --camera 0
```

Expected local weights: `checkpoints/best (1).pt` for YOLO and `checkpoints/mobilefacenet_best.pt` for MobileFaceNet. The small YuNet landmark model is bundled under `app/assets/` with its license. Reference photos go in `data/known_people/<name>/`.

Controls: **E** temporary enrollment, **V** video enrollment, **C** clear temporary references, **+/-** change threshold, **Q** quit. The camera threshold needs local calibration. This prototype uses OpenCV for its final resize, whereas the training loader uses PIL.

## Checks and limitations

```bash
python -m unittest discover -s tests -t . -v
```

The default suite uses small generated images in temporary directories, without downloading the dataset. It runs the actual preprocessing, training, extraction and evaluation code. Temporary models and metrics are deleted after each check; they do not represent recognition accuracy on VGGFace2.

| Test file | What it checks |
| --- | --- |
| `tests/test_download.py` | Pinned download arguments, authentication failure, required files including landmarks; optional live access |
| `tests/test_data_pipeline.py` | Real tiny archive extraction, traversal protection, default exploration/notebook paths, image grids, missing files, alignment geometry, incomplete landmarks, reproducible disjoint splits and pixel normalization |
| `tests/test_training.py` | Actual CPU training for both margins, finite losses, changed weights, margin warmup, checkpoint reload, real embedding extraction including partial resume, verification/open-set/CI JSON exports; CUDA AMP check when a GPU is available |
| `tests/test_recognition_evaluation.py` | Pair uniqueness, tied-score thresholds, known expected metrics, identity separation, stale-output protection and visual error exports |
| `tests/test_embedding_notebook.py` | Matched image selection and PNG/SVG/JSON projection exports |
| `tests/test_webcam_loading.py` | Checkpoint format and preprocessing compatibility |

The CUDA test is skipped on CPU-only machines. Run the live download access check separately after `hf auth login`:

```bash
# Linux: metadata requests for every required file, plus a small filename-list download
RUN_DATASET_NETWORK_TEST=1 python -m unittest tests.test_download.DownloadTests.test_live_dataset_access -v
```

In PowerShell, set `$env:RUN_DATASET_NETWORK_TEST="1"` before the same Python command, then remove it with `Remove-Item Env:RUN_DATASET_NETWORK_TEST` afterward. The live check verifies access to the large archives without downloading their full contents. Full-dataset extraction, the historical 20-epoch results, detector training and camera hardware require separate runs; passing these small checks does not establish those results.

This is a custom recognition protocol, not an official LFW or VGGFace2 benchmark reproduction. Test identities were inspected during development. Identity separation does not establish absence of near-duplicates or recording-session overlap. Bootstrap intervals condition on fixed gallery/predictions and exclude retraining uncertainty. Multiple training seeds and an untouched confirmation cohort would strengthen the comparison.
