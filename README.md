# Face detection and recognition

YOLO11n detects faces. MobileFaceNet converts aligned faces into normalized 128-dimensional embeddings for verification and identification. The recognition comparison trains the same MobileFaceNet from scratch with an ArcFace margin of 0.5 and with no angular margin.

## Where to find things

| What you want | File or folder |
| --- | --- |
| Install dependencies | [requirements.txt](requirements.txt) |
| Download VGGFace2 | [src/data/download.py](src/data/download.py) |
| Download and extract WIDER FACE | [src/data/download_widerface.py](src/data/download_widerface.py) |
| Extract image archives | [src/data/extract.py](src/data/extract.py) |
| Verify downloaded image paths | [src/data/verify.py](src/data/verify.py) |
| Explore images and generate sample grids | [notebooks/01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb), [src/data/explore_images.py](src/data/explore_images.py) |
| Summarize the downloaded filename lists | [src/data/explore.py](src/data/explore.py) |
| Align faces using five landmarks | [src/data/prepare.py](src/data/prepare.py), [src/data/alignment.py](src/data/alignment.py) |
| Create training and validation splits | [src/data/make_splits.py](src/data/make_splits.py) |
| Image resizing, augmentation and normalization | [src/data/face_dataset.py](src/data/face_dataset.py) |
| MobileFaceNet architecture | [src/models/mobilefacenet.py](src/models/mobilefacenet.py) |
| ArcFace head and angular-margin calculation | [src/models/arcface.py](src/models/arcface.py) |
| Train either recognition variant | [src/train_mobileface.py](src/train_mobileface.py) |
| Extract embeddings from a trained model | [src/extract_test_embeddings.py](src/extract_test_embeddings.py) |
| Verification and closed-set identification | [src/evaluate_embeddings.py](src/evaluate_embeddings.py) |
| Unknown rejection, confidence intervals and visual errors | [src/evaluate_additional.py](src/evaluate_additional.py) |
| Visualize both embedding spaces | [notebooks/02_embedding_comparison.ipynb](notebooks/02_embedding_comparison.ipynb) |
| Train YOLO11n from the terminal | [src/train_yolo.py](src/train_yolo.py) |
| Train and evaluate YOLO11n | [notebooks/face_detection.ipynb](notebooks/face_detection.ipynb) |
| Run the webcam demo | [app/webcam2.py](app/webcam2.py) |
| Automated reproducibility checks | [tests/](tests/) |
| Original ArcFace training settings | [configs/mobilefacenet_arcface_long_warmup.json](configs/mobilefacenet_arcface_long_warmup.json) |
| Selected presentation figures | [reports/figures/](reports/figures/) |

## 1. Install the environment

Use Python 3.12 or newer. Run all commands from the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate with `.venv\Scripts\Activate.ps1`. Keep an existing working CUDA-enabled PyTorch/torchvision installation; the requirements use minimum versions. Training and extraction default to CUDA. Both accept `--device cpu` for small checks.

There is one requirements file for the whole project. It includes regular OpenCV for YOLO and the webcam. On an Ubuntu server/container, install its missing graphical runtime library first:

```bash
sudo apt-get update
sudo apt-get install -y libgl1
```

If you previously installed headless OpenCV, switch builds before installing the merged requirements. The builds share `cv2` and should not coexist:

```bash
python -m pip uninstall -y opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
python -m pip install -r requirements.txt
```

Check the environment:

```bash
python -c "import cv2, torch; print('OpenCV:', cv2.__version__); print('CUDA:', torch.cuda.is_available())"
```

On the existing server, the earlier CUDA driver-library conflict was resolved by prefixing GPU commands with `env LD_LIBRARY_PATH=/lib/x86_64-linux-gnu`. This is specific to that server.

## 2. Download and extract VGGFace2

Authenticate with your authorized Hugging Face account, then download the pinned dataset revision:

```bash
hf auth login
python -m src.data.download
python -m src.data.extract --split both
python -m src.data.verify --split both
```

Where the data goes:

| Content | Location |
| --- | --- |
| Original image archives | `data/source/data/vggface2_train.tar.gz`, `data/source/data/vggface2_test.tar.gz` |
| Filename lists and landmark archive | `data/source/meta/` |
| Extracted training images | `data/raw/train/<identity>/*.jpg` |
| Extracted test images | `data/raw/test/<identity>/*.jpg` |

If you already have the archives, place them in those source locations and skip downloading. Preprocessing also needs `data/source/meta/bb_landmark.tar.gz`.

## 3. Explore the images

Start Jupyter:

```bash
python -m jupyter lab
```

Open `notebooks/01_data_exploration.ipynb` and run its cells. It counts identities and images, checks a sample, and displays image grids and size/brightness plots. By default it reads `data/raw/test` and compares its paths with `data/source/meta/test_list.txt`.

To explore training images instead, change the notebook's audit call to:

```python
report = explore(
    root="data/raw/train",
    list_path="data/source/meta/train_list.txt",
    sample_size=1000,
    seed=42,
)
```

Find the generated figures, CSV tables and `summary.json` in `outputs/image_exploration/`. For a filename-list summary without decoding images, run `python -m src.data.explore`; its output goes to `outputs/data_exploration/`.

## 4. Align faces and create splits

```bash
python -m src.data.prepare --split both --limit 0
python -m src.data.make_splits --seed 42
```

Alignment reads the supplied eye, nose and mouth landmarks, fits rotation/scale/translation to a fixed template, and writes 224 x 224 images. The loader resizes them to 112 x 112 and normalizes RGB pixels with `(pixel - 127.5) / 128`.

| Output | Location |
| --- | --- |
| Aligned training/test images | `data/aligned/train/`, `data/aligned/test/` |
| Alignment recipe | `data/aligned/preprocessing.json` |
| Alignment error logs | `outputs/logs/alignment_train_errors.csv`, `outputs/logs/alignment_test_errors.csv` |
| Training/validation image lists | `data/splits/mobilefacenet/train.csv`, `data/splits/mobilefacenet/val.csv` |
| Class mapping, image root and split counts | `data/splits/mobilefacenet/metadata.json` |

Splits are approximately 90/10 within each training identity. Existing split files are protected from overwriting; use a different `--output` for a new split.

## 5. Train both recognition variants

Both runs use random initialization, the same splits, seed and 20-epoch budget. Both use cross-entropy on normalized class logits. The angular margin and its warmup distinguish the two recipes.

```bash
# With ArcFace angular margin
python -m src.train_mobileface --epochs 20 --batch-size 128 --lr 0.02 --warmup-steps 1000 --margin 0.5 --margin-warmup-steps 22092 --scale 64 --seed 42 --output checkpoints/mobilefacenet_arcface_long_warmup

# Without angular margin
python -m src.train_mobileface --epochs 20 --batch-size 128 --lr 0.02 --warmup-steps 1000 --margin 0 --margin-warmup-steps 0 --scale 64 --seed 42 --output checkpoints/mobilefacenet_no_arcface
```

Each output folder contains `best.pt`, `last.pt`, `history.json`, `loss_curves.png`, `config.json`, `run_environment.json` and `diagnostics.json`. Use a new folder for a fresh run. To resume, repeat the same arguments and append `--resume <output-folder>/last.pt`.

## 6. Evaluate a trained model

Example for the zero-margin model:

```bash
python -m src.extract_test_embeddings --checkpoint checkpoints/mobilefacenet_no_arcface/best.pt --root data/aligned/test --train-metadata data/splits/mobilefacenet/metadata.json --output outputs/defense/mobilefacenet_no_arcface
python -m src.evaluate_embeddings --embeddings outputs/defense/mobilefacenet_no_arcface/test_embeddings.pt --output outputs/defense/mobilefacenet_no_arcface/metrics
python -m src.evaluate_additional --base outputs/defense/mobilefacenet_no_arcface --mode open
python -m src.evaluate_additional --base outputs/defense/mobilefacenet_no_arcface --mode ci
python -m src.evaluate_additional --base outputs/defense/mobilefacenet_no_arcface --mode errors
```

For the ArcFace model, change the checkpoint to `checkpoints/mobilefacenet_arcface_long_warmup/best.pt` and use a separate output folder such as `outputs/evaluation/mobilefacenet_long_warmup` in every command.

Where to find results inside the chosen output folder:

| File or directory | What it contains |
| --- | --- |
| `test_embeddings.pt` | Cached 128D embeddings and image/protocol metadata |
| `extraction_metadata.json` | Checkpoint/image fingerprints and extraction settings |
| `metrics/metrics.json` | AUC, EER, calibrated verification results, Rank-1/5 and macro-F1 |
| `metrics/verification_pairs.npz` | Pair scores for ROC and similarity plots |
| `metrics/identity_metrics.csv` | Per-identity identification measures |
| `metrics/identification_predictions.csv` | Query-level predictions |
| `metrics/*.png` | Verification ROC, score distributions and confusion previews |
| `additional/open_set_metrics.json` | Unknown rejection and accepted correct-identification results |
| `additional/confidence_intervals.json` | Identity-bootstrap 95% intervals |
| `additional/*.png` | Correct/incorrect match examples and per-identity recall plot |

The 500 test identities are separate from training classes. Of these, 100 calibrate thresholds and 400 provide final verification and closed-set identification results. Open-set search enrolls 200 of the 400 and treats the other 200 as unknown. Calibration targets can differ from actual final error rates.

To visualize the two embedding spaces, open `notebooks/02_embedding_comparison.ipynb`, set `FILES` to the two caches and choose `OUTPUT`. It saves PNG, SVG and JSON files. Both panels use the same identities/photos; independent t-SNE layouts are illustrative and cannot establish quantitative improvement.

## 7. Use the existing server data

The existing server has data in `~/aymane/face-recognition/data` and the updated code in `~/aymane/face-recognition-defense`.

- For training, append `--splits "$HOME/aymane/face-recognition/data/splits/mobilefacenet"` to the training command.
- For extraction, use `--root "$HOME/aymane/face-recognition/data/aligned/test"` and `--train-metadata "$HOME/aymane/face-recognition/data/splits/mobilefacenet/metadata.json"`.
- For exploration, set the notebook's `root` and `list_path` to the corresponding absolute paths.
- The original ArcFace evaluation outputs are in `~/aymane/face-recognition/outputs/evaluation/mobilefacenet_long_warmup/`.
- The zero-margin outputs are in `~/aymane/face-recognition-defense/outputs/defense/mobilefacenet_no_arcface/`.

## 8. Train the detector or run the webcam

Download the WIDER FACE training/validation images and annotations before opening the YOLO notebook:

```bash
python -m src.data.download_widerface
```

This uses the public [CUHK dataset mirror](https://huggingface.co/datasets/CUHK-CSE/wider_face/tree/833d07e7bf3860f294242312fe95eed0561eeb17/data), pinned to a fixed revision. It downloads about 1.8 GB of archives, checks SHA-256 hashes, safely extracts files, and checks that all 12,880 training and 3,226 validation images match the annotation lists. Archives are cached under `data/source/wider_face/data/`; extracted images and annotations go under `data/raw/wider_face/`:

```text
data/raw/wider_face/
|-- WIDER_train/images/
|-- WIDER_val/images/
`-- wider_face_split/
    |-- wider_face_train_bbx_gt.txt
    `-- wider_face_val_bbx_gt.txt
```

For a small download check without the image archives:

```bash
python -m src.data.download_widerface --annotations-only
```

If the accelerated Hugging Face backend stalls, use the standard HTTP backend (the mode verified for the full local download):

```bash
HF_HUB_DISABLE_XET=1 python -m src.data.download_widerface
```

In PowerShell, set `$env:HF_HUB_DISABLE_XET="1"` before the Python command.

The annotations-only check is not sufficient for training. The full command reuses cached downloads; rerunning extraction safely replaces files. Use `--archive-dir` and `--output-dir` to choose other locations, then set `WIDER_FACE_ROOT` to the extracted location before starting Jupyter. No Hugging Face login is required for this public source. Follow the [dataset's usage terms](https://mmlab.ie.cuhk.edu.hk/projects/WIDERFace/index.html).

Open `notebooks/face_detection.ipynb` and run preparation before training/validation. Labels and dataset configuration are generated under `data/processed/wider_yolo/`; training runs go under `outputs/detection/`. Validation expects a checkpoint at `checkpoints/yolo11n_wider_face/best.pt`.

After running the notebook's data-preparation cells, the same training function can be launched directly on the server:

```bash
python -m src.train_yolo --device 0
```

Defaults: pretrained `yolo11n.pt`, 50 epochs, batch 8, 640-pixel images, AdamW with initial learning rate 0.002, and two loader workers. Ultralytics may fetch initial weights on first use. Both the notebook and CLI call `src.train_yolo.train_yolo`; changing that function changes both workflows. Existing run directories are protected: use `--output outputs/detection/new_run` for another experiment.

Find `weights/best.pt`, `weights/last.pt`, `results.csv`, `args.yaml` and the generated training/validation figures under the chosen run directory. `results.csv` contains the per-epoch losses and validation measures used for later plots. To evaluate the new best checkpoint in the notebook, set `MODEL_PATH` to that run's `weights/best.pt` (the notebook's default path is for an externally supplied checkpoint).

For the webcam, run on a computer with a camera and graphical desktop:

```bash
python -m app.webcam2 --camera 0
```

The demo expects YOLO weights at `checkpoints/best (1).pt`, recognition weights at `checkpoints/mobilefacenet_best.pt`, and reference photos under `data/known_people/<name>/`. The YuNet landmark model and its license are bundled in `app/assets/`.

Controls: **E** temporary enrollment, **V** video enrollment, **C** clear temporary references, **+/-** change threshold, **Q** quit. Calibrate the threshold for the camera. The webcam uses OpenCV for final resizing, whereas the training loader uses PIL.

## 9. Run the tests

```bash
python -m unittest discover -s tests -t . -v
```

| Test file | Coverage |
| --- | --- |
| [test_widerface_download.py](tests/test_widerface_download.py) | WIDER FACE archive checksums, extraction layout, unsafe ZIP rejection, CRC failure and optional live download |
| [test_download.py](tests/test_download.py) | Download arguments, authentication and required files; optional live access |
| [test_data_pipeline.py](tests/test_data_pipeline.py) | Extraction, exploration paths, alignment, incomplete landmarks, splits and normalization |
| [test_yolo_training.py](tests/test_yolo_training.py) | Real YOLO11n CPU/CUDA training, changed weights, validation losses, checkpoint reload and inference |
| [test_training.py](tests/test_training.py) | Both margin variants, checkpoints, real embedding extraction/resume and evaluation |
| [test_recognition_evaluation.py](tests/test_recognition_evaluation.py) | Known expected metrics, calibration thresholds, identity separation and error exports |
| [test_embedding_notebook.py](tests/test_embedding_notebook.py) | Matched projection samples and figure exports |
| [test_webcam.py](tests/test_webcam.py) | Reference matching, image preprocessing, box clipping, YuNet and optional local checkpoint checks |
| [test_webcam_loading.py](tests/test_webcam_loading.py) | Checkpoint and preprocessing compatibility |

The tests generate tiny image fixtures and temporary models; they do not overwrite project data. The GPU test runs automatically when CUDA is available. To run it alone:

```bash
python -m unittest tests.test_training.TrainingTests.test_cuda_amp_training_for_both_margins -v
```

It must finish with `OK` without being skipped to count as a GPU check. The small GPU workflow has passed on the team's server. It does not reproduce the full 20-epoch results.

For the YOLO CUDA/AMP check on the server:

```bash
env LD_LIBRARY_PATH=/lib/x86_64-linux-gnu python -m unittest tests.test_yolo_training.YoloTrainingTests.test_cuda_yolo_training_validation_and_checkpoint_reload -v
```

This test trains YOLO11n for one epoch on generated box images, validates, saves and reloads checkpoints, and runs inference. It checks finite losses and changed parameters rather than a minimum mAP. The fixture starts from the installed architecture YAML; it does not fetch pretrained weights. Depending on the installed Ultralytics version, its own GPU AMP compatibility probe may fetch a small model. The test checks AdamW optimizer step counts and changes across all trainable tensors, and prints the initial/final AMP loss scale. The CUDA fixture has 256 training images and sets nominal batch size to 2, matching its minibatch size. This permits an optimizer attempt every minibatch while AMP adjusts its loss scale. Full training retains nominal batch size 64; the CLI exposes it as `--nominal-batch-size`. It must finish with `OK` without being skipped. CPU smoke training passed locally, and the CUDA/AMP smoke test passed on the team's Tesla T4 with 122 AdamW updates and 250 changed trainable tensors. This does not reproduce full-dataset accuracy.

For the live dataset-access check after `hf auth login`:

```bash
RUN_DATASET_NETWORK_TEST=1 python -m unittest tests.test_download.DownloadTests.test_live_dataset_access -v
```

This checks access to the large archives and downloads only a small filename list. In PowerShell, set `$env:RUN_DATASET_NETWORK_TEST="1"` before the Python command and remove it afterward with `Remove-Item Env:RUN_DATASET_NETWORK_TEST`.

For the WIDER FACE live check (archive metadata plus the small annotation ZIP):

```bash
RUN_WIDERFACE_NETWORK_TEST=1 python -m unittest tests.test_widerface_download.WiderFaceDownloadTests.test_live_archive_access_and_annotation_download -v
```

The normal suite keeps this network test disabled. It never downloads the large image ZIPs. The full download command above checks those archives and the extracted dataset.

## Code contracts and documentation

Public Python functions/classes have docstrings describing their inputs, outputs and assumptions. For example, inspect the calibration rule with `help(src.evaluate_embeddings.far_threshold)` after importing that module, or read the function's docstring in your editor. The data-conversion functions in the detector notebook are documented too.

### Image and label formats

- VGGFace2 raw/aligned images live under `<root>/<identity>/*.jpg`. Landmark CSV rows use `NAME_ID` without `.jpg` and five `P1X,P1Y,...,P5X,P5Y` pixel-coordinate pairs.
- Recognition split CSVs have `path,label` columns. Paths are relative to the `image_root` recorded in split metadata; labels index `class_to_idx`. Both train and validation include the training identities but use different images.
- MobileFaceNet takes `N x 3 x 112 x 112` RGB tensors normalized with `(pixel - 127.5) / 128` and returns `N x 128` unit vectors. The training head adds the target-class angular margin before cross-entropy. Gallery search uses the backbone without the head.
- WIDER FACE annotations contain an image path, a face count and pixel bounding-box records. The notebook clips boxes to image bounds and writes YOLO rows `0 center_x center_y width height`, normalized to image dimensions. Zero-face images retain empty label files.

### Checkpoints and cached embeddings

MobileFaceNet checkpoints contain `config`, `metadata`, `model`, `head`, optimizer/scheduler/scaler state, epoch/batch progress, history, diagnostics and RNG states. `best.pt` is selected by internal validation classification accuracy, not the final test identification score. Resume requires the original training settings and split fingerprint.

An embedding cache contains `embeddings`, `labels`, `paths`, `identities`, `completed`, `signature`, `protocol` and `training_config`. Row i refers to the same image in every row-aligned field. The signature records checkpoint/manifest hashes, normalization and extraction precision. The protocol lists the disjoint calibration/evaluation identities. Partial caches resume only when their signature matches; they are atomically replaced when complete.

YOLO checkpoints follow Ultralytics' format and are loaded with `YOLO(path)`. They are separate from the MobileFaceNet checkpoint format.

### Reading the evaluation outputs

JSON rates are fractions: `0.9471` means approximately 94.71%. Cosine scores and thresholds are similarities, not probabilities. Calibration chooses thresholds on reserved identities; evaluation applies them unchanged to other identities. Tied calibration scores are handled conservatively.

Verification asks whether two images match; FAR/TAR count decisions per pair. Closed-set identification ranks a query against enrolled identities, using the normalized mean of five gallery embeddings per identity. Open-set search also tests unknown identities: FPIR is per unknown search, and TPIR requires both acceptance and the correct first identity. Bootstrap intervals resample identities with fixed gallery/predictions; model timing excludes detection, preprocessing and gallery search.

The webcam uses the best individual reference-photo score rather than the offline evaluation's five-photo mean prototype. Its preprocessing and capture conditions also differ, so offline thresholds must not be presented as a validated camera threshold.

## Recorded results and limits

| Measure | Without margin | With margin |
| --- | ---: | ---: |
| Closed-set Rank-1 | 92.77% | 94.71% |
| Closed-set Rank-5 | 97.18% | 97.32% |
| Macro-F1 | 0.9142 | 0.9353 |
| Verification ROC AUC | 0.97790 | 0.97894 |
| Approximate verification EER | 7.35% | 6.36% |
| Open-set TPIR at the 0.1% calibration FPIR target | 60.43% | 81.99% |
| Actual final FPIR at that threshold | 0.511% | 0.353% |

Recorded detection performance: 67.47% mAP@0.50 and 35.70% mAP@0.50:0.95 on the converted WIDER FACE validation set (3,226 images, 39,696 annotations).

These are single-run results from a custom protocol. Recognition was evaluated on aligned crops independently of the detector. Test identities were inspected during development; near-duplicate/session separation remains unverified. Bootstrap intervals condition on fixed galleries and predictions. The original detector was trained on Kaggle; its original per-epoch CSV is absent. Full-dataset runs, full detector training and camera hardware are separate from the small automated checks. Tracking and deployment remain future work.

Datasets, weights, embeddings, generated JSON metrics and individual predictions are ignored by Git. Keep local outputs if you need to plot historical results; regeneration requires the matching data and checkpoints. Existing local JSON copies are under `outputs/reports/`.
