"""Five-point alignment using the supplied training recipe and YuNet landmarks."""

import cv2
import numpy as np


TEMPLATE = np.array([
    [38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
    [41.5493, 92.3655], [70.7299, 92.2041],
], dtype=np.float64) * 2.0


def similarity_matrix(source, target):
    """Fit translation, rotation and uniform scale without reflection."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != (5, 2) or target.shape != (5, 2):
        raise ValueError("Expected five pairs of landmark coordinates")
    if not np.isfinite(source).all() or not np.isfinite(target).all():
        raise ValueError("Non-finite landmark coordinates")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    x = source - source_mean
    y = target - target_mean
    denominator = np.sum(x * x)
    if denominator < 1e-8:
        raise ValueError("Degenerate landmarks")
    u, singular_values, vt = np.linalg.svd(x.T @ y)
    correction = np.eye(2)
    correction[-1, -1] = np.linalg.det(u @ vt)
    rotation = u @ correction @ vt
    scale = np.sum(singular_values * np.diag(correction)) / denominator
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid alignment scale")
    linear = scale * rotation
    translation = target_mean - source_mean @ linear
    return np.column_stack([linear.T, translation])


def align_face(image, points):
    """Warp a BGR image to 224 x 224 using five landmarks and the fixed template."""
    matrix = similarity_matrix(points, TEMPLATE)
    return cv2.warpAffine(image, matrix, (224, 224), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


class FaceAligner:
    """Find YuNet landmarks within a YOLO box and apply the training alignment template."""
    def __init__(self, model_path):
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing landmark model: {model_path}. See README.md.")
        self.detector = cv2.FaceDetectorYN.create(str(model_path), "", (320, 320),
                                                score_threshold=0.8)

    def align(self, frame, box):
        """Return an aligned BGR crop, or None if no sufficiently overlapping landmark detection is usable."""
        x1, y1, x2, y2 = box
        height, width = frame.shape[:2]
        # Include context around the YOLO box for landmark detection.
        margin = int(max(x2 - x1, y2 - y1) * 0.25)
        left, top = max(0, x1 - margin), max(0, y1 - margin)
        right, bottom = min(width, x2 + margin), min(height, y2 + margin)
        region = frame[top:bottom, left:right]
        resized = cv2.resize(region, (320, 320))
        _, detections = self.detector.detect(resized)
        if detections is None or len(detections) == 0:
            return None
        scale = np.array([region.shape[1], region.shape[0]]) / 320.0
        best_points, best_iou = None, 0.3
        for detection in detections:
            start = detection[:2] * scale + [left, top]
            end = start + detection[2:4] * scale
            overlap = np.maximum(0, np.minimum(end, [x2, y2]) - np.maximum(start, [x1, y1]))
            intersection = float(np.prod(overlap))
            union = float(np.prod(end - start)) + (x2 - x1) * (y2 - y1) - intersection
            iou = intersection / union if union > 0 else 0
            if iou > best_iou:
                # YuNet order: image-left eye, image-right eye, nose, left/right mouth.
                best_points = detection[4:14].reshape(5, 2) * scale + [left, top]
                best_iou = iou
        if best_points is None:
            return None
        try:
            return align_face(frame, best_points)
        except (ValueError, np.linalg.LinAlgError):
            return None
