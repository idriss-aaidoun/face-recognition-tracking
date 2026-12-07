"""YOLO detection -> five-point alignment -> MobileFaceNet -> cosine comparison.

Includes video enrollment: press V, type a name, then slowly turn your head.
Frames are sampled from the live video, filtered (one face, sharp, diverse),
saved to data/known_people/<name>/ and added to the reference library.
"""

import argparse
import re
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.data.alignment import FaceAligner
from src.models.mobilefacenet import load_recognizer


ROOT = Path(__file__).resolve().parents[1]
WINDOW = "Face recognition prototype"


def face_tensor(face):
    # shortcut: final resize remains OpenCV linear; confirm against the training loader.
    """Resize an aligned BGR face to 112 x 112, convert to RGB and normalize CHW pixels."""
    face = cv2.resize(face, (112, 112))
    rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
    pixels = (rgb.astype(np.float32) - 127.5) / 128.0
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy())


def crop_faces(frame, boxes, aligner):
    """Clamp boxes to the frame and return aligned tensors (or None) with pixel coordinates."""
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
    """Run YOLO at confidence 0.5 and attempt landmark alignment for each face box."""
    result = detector.predict(frame, conf=0.5, device=str(device),
                              verbose=False, save=False)[0]
    return crop_faces(frame, result.boxes.xyxy.cpu().numpy(), aligner)


@torch.inference_mode()
def load_library(directory, detector, recognizer, device, aligner):
    """Embed reference photos containing exactly one usable aligned face.

    Return parallel name/embedding lists, retaining one reference per photo.
    Unreadable or ambiguous images are skipped with a diagnostic message."""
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
    """Compare a normalized embedding with reference photos and threshold its best cosine score."""
    if not references:
        return "Unknown", None
    scores = torch.stack(references) @ embedding
    index = int(scores.argmax())
    score = float(scores[index])
    return (names[index] if score >= threshold else "Unknown"), score


def ask_name(camera):
    """Type a name directly in the OpenCV window (keeps the preview live).
    Enter validates, Esc cancels. Returns None if cancelled."""
    text = ""
    while True:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("Webcam stopped returning frames.")
        preview = cv2.flip(frame, 1)
        cv2.putText(preview, "Person's name (Enter = OK, Esc = cancel):",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(preview, text + "_", (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(WINDOW, preview)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            return None
        if key in (13, 10):
            if text.strip():
                return text.strip()
        elif key in (8, 127):
            text = text[:-1]
        elif 32 <= key <= 126 and len(text) < 30:
            text += chr(key)


def sharpness(frame, box):
    """Variance of the Laplacian on the face region (higher = sharper)."""
    x1, y1, x2, y2 = box
    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


@torch.inference_mode()
def enroll_from_video(camera, detector, recognizer, device, aligner, library, name,
                      duration=10.0, sample_every=0.2, max_frames=20,
                      min_diversity=0.97, min_sharpness=30.0, countdown=3.0):
    """Record the face for `duration` seconds, sample frames over time, keep the
    good and diverse ones, save them to disk and return (names, embeddings)."""
    safe_name = re.sub(r"[^\w\-]", "_", name.strip()) or "person"
    person_dir = library / safe_name
    person_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")

    # Countdown so the person can get ready
    t0 = time.time()
    while time.time() - t0 < countdown:
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("Webcam stopped returning frames.")
        preview = cv2.flip(frame, 1)
        remaining = countdown - (time.time() - t0)
        cv2.putText(preview, f"Get ready... {remaining:.0f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.imshow(WINDOW, preview)
        if cv2.waitKey(1) & 0xFF == 27:
            return [], []

    kept = []
    start = time.time()
    last_sample = -sample_every

    while True:
        elapsed = time.time() - start
        if elapsed >= duration or len(kept) >= max_frames:
            break
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError("Webcam stopped returning frames.")

        preview = cv2.flip(frame, 1)
        cv2.putText(preview, "Slowly turn your head from left to right",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(preview,
                    f"{elapsed:4.1f}/{duration:.0f}s | {len(kept)} images kept | Esc: cancel",
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.imshow(WINDOW, preview)
        if cv2.waitKey(1) & 0xFF == 27:
            break

        # Temporal sampling = the "split" of the video into frames
        if elapsed - last_sample < sample_every:
            continue
        last_sample = elapsed

        faces, boxes = detect_faces(detector, frame, device, aligner)
        if len(faces) != 1 or faces[0] is None:
            continue  # no face, several faces, or alignment impossible
        if sharpness(frame, boxes[0]) < min_sharpness:
            continue  # motion blur
        emb = recognizer(faces[0].unsqueeze(0).to(device))[0]

        # Diversity: skip frames nearly identical to ones already kept
        if kept and float((torch.stack(kept) @ emb).max()) > min_diversity:
            continue

        kept.append(emb)
        # Full non-mirrored frame so load_library can re-read it next launch
        cv2.imwrite(str(person_dir / f"video_{stamp}_{len(kept):02d}.jpg"), frame)

    return [safe_name] * len(kept), kept


def main():
    """Run the local camera prototype with reference loading and interactive enrollment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.35,
                        help="Cosine similarity cutoff; tune for your camera.")
    parser.add_argument("--video-duration", type=float, default=10.0,
                        help="Seconds of video recorded during video enrollment.")
    parser.add_argument("--video-frames", type=int, default=20,
                        help="Maximum number of frames kept per video enrollment.")
    args = parser.parse_args()
    if not -1 <= args.threshold <= 1:
        parser.error("--threshold must be between -1 and 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    detector_path = ROOT / "checkpoints/best (1).pt"
    recognizer_path = ROOT / "checkpoints/mobilefacenet_best.pt"
    for path in (detector_path, recognizer_path):
        if not path.is_file():
            parser.error(f"Missing trained checkpoint: {path}. See README.md.")
    detector = YOLO(detector_path)
    recognizer = load_recognizer(recognizer_path, device)
    aligner = FaceAligner(ROOT / "app/assets/face_detection_yunet_2023mar.onnx")
    library = ROOT / "data/known_people"
    library.mkdir(parents=True, exist_ok=True)
    names, references = load_library(library, detector, recognizer, device, aligner)
    library_size = len(references)
    print(f"Loaded {library_size} reference photos for {len(set(names))} people.")
    print(f"Device: {device}. Detector classes: {detector.names}")
    print("E: enroll one visible face | V: video enroll | C: clear | +/-: threshold | Q: quit")
    camera = cv2.VideoCapture(args.camera)
    message = "Known people loaded; E = temporary enrollment, V = video enrollment"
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
                cv2.putText(frame, f"E enroll | V video | C clear | +/- threshold {args.threshold:.2f} | Q quit",
                            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.putText(frame, message, (10, 50), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (255, 255, 255), 1)
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("e"), ord("E")):
                    if len(faces) == 1 and 0 in embeddings:
                        names[library_size:] = ["Enrolled person"]
                        references[library_size:] = [embeddings[0].clone()]
                        message = "Temporary enrollment added; C clears it"
                    else:
                        message = "Enrollment needs one face with detectable landmarks"
                elif key in (ord("v"), ord("V")):
                    person_name = ask_name(camera)
                    if person_name is None:
                        message = "Video enrollment cancelled"
                    else:
                        new_names, new_refs = enroll_from_video(
                            camera, detector, recognizer, device, aligner, library,
                            person_name, duration=args.video_duration,
                            max_frames=args.video_frames)
                        if new_refs:
                            # Insert before temporary enrollments so that C does not erase them
                            names[library_size:library_size] = new_names
                            references[library_size:library_size] = new_refs
                            library_size += len(new_refs)
                            message = f"{len(new_refs)} images enrolled for {new_names[0]}"
                        else:
                            message = "Video enrollment failed: no usable face frames"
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
