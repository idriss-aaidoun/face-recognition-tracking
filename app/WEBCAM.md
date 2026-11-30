# Webcam face recognition prototype

Uses `checkpoints/best (1).pt` for YOLO detection and `checkpoints/mobilefacenet_best.pt` for
128-dimensional face embeddings. No training is performed. The ArcFace loss/head
is used during training; inference compares normalized embeddings with cosine similarity.

## Run on Windows (PowerShell)

Run commands from the repository root. With standard Python 3.12 installed:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m app.webcam --camera 0 --threshold 0.341
```

Before launching, put your trusted trained YOLO and MobileFaceNet checkpoints at
the paths above. They are not distributed with the repository. If the local
environment has already been set up, only the last command is needed.
Use `--camera 1` for a different camera, or `--threshold 0.341` to change the initial
matching cutoff. CUDA is used when available; otherwise inference runs on CPU.

Click the preview to give it keyboard focus:

- **E**: enroll the only visible face. A new enrollment replaces the previous one.
- **C**: clear temporary enrollment (the photo library stays active).
- **+ / -**: adjust the cosine similarity threshold.
- **Q / Escape**: quit. Closing the preview also stops the camera.

The preview is mirrored like a selfie; labels remain readable.
Keypress enrollment stays in memory and disappears on exit. No camera images or video are saved.
The displayed score is cosine similarity, not a probability. The initial 0.35
threshold is a starting point, not a calibrated accuracy guarantee.

## Known people and name labels

Create one folder per person under `data/known_people`, and add clear JPG or PNG
photos with exactly one face each:

```text
data/known_people/
  Alice/
    front.jpg
    another.png
  Bob/
    front.jpg
```

Restart `python -m app.webcam --camera 0 --threshold 0.341` after changing the library. At startup,
the app detects and embeds each reference face using the same preprocessing as
the webcam. The folder name becomes the label. Multiple photos per person are
supported; the best matching photo determines the name. Faces below the matching
threshold are labeled `Unknown`. Unreadable images and photos with zero or multiple
detected faces, or faces without usable landmarks, are skipped with a message in
the terminal. Webcam detections without landmarks show `Alignment unavailable`
and cannot be enrolled or matched.

Keep reference photos facing forward in good light. Folder names should use
simple Latin characters for OpenCV's built-in text renderer.

## Five-point alignment

Both library photos and webcam faces use this pipeline:

1. YOLO detects face boxes.
2. YuNet estimates five landmarks inside each box with some surrounding context.
3. The supplied `similarity_matrix` SVD algorithm maps the landmarks to the
   supplied 224-pixel template, without reflection.
4. OpenCV warps to 224x224 with linear interpolation and constant black borders.
5. The aligned image is resized to 112x112, converted to RGB, and normalized with
   `(pixel - 127.5) / 128` before MobileFaceNet inference.

The small [OpenCV YuNet model](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)
is included in `app/assets/`, along with its MIT license. It uses the installed OpenCV;
no extra Python packages are required. If missing, download it with PowerShell:

```powershell
Invoke-WebRequest https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -OutFile app/assets/face_detection_yunet_2023mar.onnx
```

Expected model SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.
YuNet's landmark ordering follows the [OpenCV documentation](https://legacy-docs.opencv.org/4.x/d0/dd4/tutorial_dnn_face.html).

## Limits

The MobileFaceNet inference class was reconstructed from checkpoint layer names
and shapes using the standard architecture; strict loading checks every weight.
Weights do not encode strides or the full forward pass, so a successful load alone
cannot prove equivalence to the original training class.
Alignment now uses the supplied preparation transform and warp settings. The
training image loader's final resize has not been supplied, so 224-to-112 resizing
still uses OpenCV linear interpolation. Live images are not JPEG-encoded and
decoded at quality 95 as the prepared dataset was. YuNet landmarks can also differ
from the dataset's supplied landmarks. These differences and webcam conditions
mean benchmark thresholds still need live calibration. Alignment adds CPU work
per detected face. There is no liveness detection.
Only load trusted checkpoints: the Ultralytics model uses Python serialization.

## Check without opening the webcam

```powershell
.venv\Scripts\python.exe -m unittest tests.test_webcam -v
```

The trained-checkpoint smoke test runs when both local weights are present and
is skipped on a fresh clone. The other webcam checks run without those weights
and do not open the camera. Reference portraits under `data/known_people` remain
local and are ignored by Git.
