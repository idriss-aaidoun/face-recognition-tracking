# Datasets

YOLO11n uses WIDER FACE images and bounding-box annotations. The detection notebook converts the training and validation annotations to YOLO labels and evaluates detection on the converted validation split.

MobileFaceNet uses VGGFace2 identity labels and five-point landmarks. The preparation script aligns faces to a 224-pixel template. The model receives aligned 112×112 RGB crops after resizing and normalization. The training and validation manifests split images within the training identities. Final recognition evaluation uses a separate test set whose identities do not occur in training. Of its 500 identities, 100 are reserved for verification threshold calibration and 400 are used for final verification and closed-set identification.

See the [README](README.md) for dataset locations and preparation commands.
