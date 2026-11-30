"""YOLO detection -> five-point alignment -> MobileFaceNet -> cosine comparison."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.data.alignment import FaceAligner
from src.models.mobilefacenet import load_recognizer


ROOT = Path(__file__).resolve().parents[1]


def face_tensor(face):
    # shortcut: final resize remains OpenCV linear; confirm against the training loader.
    face = cv2.resize(face, (112, 112))
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    pixels = (rgb.astype(np.float32) - 127.5) / 128.0
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy())


def crop_faces(frame, boxes, aligner):
    height, width = frame.shape[:2]
    faces, coordinates = [], []
    for x1, y1, x2, y2 in boxes:
        x1, x2 = np.clip([int(x1), int(x2)], 0, width)
        y1, y2 = np.clip([int(y1), int(y2)], 0, height)
        if x2 <= x1 or y2 <= y1:
            continue
        aligned = aligner.align(frame, (x1, y1, x2, y2))
        faces.append(face_tensor(aligned) if aligned is not None else None)
        coordinates.append((x1, y1, x2, y2))
    return faces, coordinates


def detect_faces(detector, frame, device, aligner):
    result = detector.predict(frame, conf=0.5, device=str(device),
                              verbose=False, save=False)[0]
    return crop_faces(frame, result.boxes.xyxy.cpu().numpy(), aligner)


@torch.inference_mode()
def load_library(directory, detector, recognizer, device, aligner):
    names, references = [], []
    for person in sorted(directory.iterdir()):
        if not person.is_dir():
            continue
        for path in sorted(person.iterdir()):
            if path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            image = cv2.imread(str(path))
            if image is None:
                print(f"Skipping unreadable image: {path}")
                continue
            faces, _ = detect_faces(detector, image, device, aligner)
            if len(faces) != 1:
                print(f"Skipping {path}: expected one face, found {len(faces)}")
                continue
            if faces[0] is None:
                print(f"Skipping {path}: facial landmarks unavailable")
                continue
            references.append(recognizer(faces[0].unsqueeze(0).to(device))[0])
            names.append(person.name)
    return names, references


def match_face(embedding, names, references, threshold):
    if not references:
        return "Unknown", None
    scores = torch.stack(references) @ embedding
    index = int(scores.argmax())
    score = float(scores[index])
    return (names[index] if score >= threshold else "Unknown"), score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.35,
                        help="Cosine similarity cutoff; tune for your camera.")
    args = parser.parse_args()
    if not -1 <= args.threshold <= 1:
        parser.error("--threshold must be between -1 and 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector_path = ROOT / "checkpoints/best (1).pt"
    recognizer_path = ROOT / "checkpoints/mobilefacenet_best.pt"
    for path in (detector_path, recognizer_path):
        if not path.is_file():
            parser.error(f"Missing trained checkpoint: {path}. See app/WEBCAM.md.")
    detector = YOLO(detector_path)
    recognizer = load_recognizer(recognizer_path, device)
    aligner = FaceAligner(ROOT / "app/assets/face_detection_yunet_2023mar.onnx")
    library = ROOT / "data/known_people"
    library.mkdir(exist_ok=True)
    names, references = load_library(library, detector, recognizer, device, aligner)
    library_size = len(references)
    print(f"Loaded {library_size} reference photos for {len(set(names))} people.")
    print(f"Device: {device}. Detector classes: {detector.names}")
    print("E: enroll one visible face | C: clear | +/-: threshold | Q: quit")
    camera = cv2.VideoCapture(args.camera)
    message = "Known people loaded; E adds a temporary enrollment"
    window = "Face recognition prototype"
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {args.camera}. Try another --camera index or check camera permissions.")
        with torch.inference_mode():
            while True:
                ok, frame = camera.read()
                if not ok:
                    raise RuntimeError("Webcam stopped returning frames.")
                faces, boxes = detect_faces(detector, frame, device, aligner)
                valid = [i for i, face in enumerate(faces) if face is not None]
                embeddings = {}
                if valid:
                    batch = torch.stack([faces[i] for i in valid]).to(device)
                    embeddings = dict(zip(valid, recognizer(batch)))
                # Mirror only the preview, keeping inference consistent with reference photos.
                frame = cv2.flip(frame, 1)
                for index, (x1, y1, x2, y2) in enumerate(boxes):
                    x1, x2 = frame.shape[1] - x2, frame.shape[1] - x1
                    name, score = "Alignment unavailable", None
                    if index in embeddings:
                        name, score = match_face(embeddings[index], names, references, args.threshold)
                    label = name if score is None else f"{name} {score:.2f}"
                    color = (0, 200, 0) if score is not None and score >= args.threshold else (0, 0, 255)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, label, (x1, max(20, y1 - 8)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                cv2.putText(frame, f"E enroll | C clear | +/- threshold {args.threshold:.2f} | Q quit",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, message, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1)
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("e"), ord("E")):
                    if len(faces) == 1 and 0 in embeddings:
                        names[library_size:] = ["Enrolled person"]
                        references[library_size:] = [embeddings[0].clone()]
                        message = "Temporary enrollment added; C clears it"
                    else:
                        message = "Enrollment needs one face with detectable landmarks"
                elif key in (ord("c"), ord("C")):
                    del names[library_size:]
                    del references[library_size:]
                    message = "Temporary enrollment cleared; photo library still active"
                elif key in (ord("+"), ord("=")):
                    args.threshold = min(1.0, args.threshold + 0.05)
                elif key == ord("-"):
                    args.threshold = max(-1.0, args.threshold - 0.05)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
