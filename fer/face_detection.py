"""Module 1 - Image acquisition, preprocessing and face detection.

Primary detector : OpenCV Haar cascade (as proposed in the design).
Fallback detector: dlib HOG frontal detector, used when the cascade finds no
                   face (improves recall on tilted / poorly lit faces).
Preprocessing    : grayscale + CLAHE (contrast-limited histogram equalisation)
                   to reduce the effect of uneven illumination.
"""
from __future__ import annotations

import base64
import os
from dataclasses import dataclass

import cv2
import numpy as np

try:  # dlib is optional for this module
    import dlib  # type: ignore
except Exception:  # pragma: no cover
    dlib = None


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    source: str  # "haar" or "hog"

    def as_list(self):
        return [int(self.x), int(self.y), int(self.w), int(self.h)]


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def decode_image(data: str | bytes) -> np.ndarray:
    """Decode a data-URL / base64 string / raw bytes into a BGR image."""
    if isinstance(data, str):
        if "," in data[:100]:
            data = data.split(",", 1)[1]
        data = base64.b64decode(data)
    arr = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image (expected JPG or PNG).")
    return img


def to_gray(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim == 2:
        return bgr
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def enhance(gray: np.ndarray) -> np.ndarray:
    """Illumination normalisation (CLAHE)."""
    return _CLAHE.apply(gray)


def limit_size(bgr: np.ndarray, max_side: int = 960) -> tuple[np.ndarray, float]:
    """Downscale very large uploads for speed. Returns (image, scale)."""
    h, w = bgr.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return bgr, 1.0
    f = max_side / s
    return cv2.resize(bgr, (int(w * f), int(h * f)), interpolation=cv2.INTER_AREA), f


def _find_cascade() -> str | None:
    names = ["haarcascade_frontalface_default.xml"]
    dirs = []
    if hasattr(cv2, "data") and getattr(cv2.data, "haarcascades", None):
        dirs.append(cv2.data.haarcascades)
    dirs += [os.path.join(os.path.dirname(__file__), "..", "models"),
             "/usr/share/opencv4/haarcascades", "/usr/share/opencv/haarcascades"]
    for d in dirs:
        for n in names:
            p = os.path.join(d, n)
            if os.path.isfile(p):
                return p
    return None


class FaceDetector:
    def __init__(self, min_face: int = 40):
        self.min_face = min_face
        path = _find_cascade()
        self.cascade = cv2.CascadeClassifier(path) if path else None
        if self.cascade is not None and self.cascade.empty():
            self.cascade = None
        self.hog = dlib.get_frontal_face_detector() if dlib is not None else None

    @property
    def available(self) -> bool:
        return self.cascade is not None or self.hog is not None

    @property
    def name(self) -> str:
        parts = []
        if self.cascade is not None:
            parts.append("OpenCV Haar cascade")
        if self.hog is not None:
            parts.append("dlib HOG (fallback)")
        return " + ".join(parts) or "unavailable"

    def detect(self, gray: np.ndarray, max_faces: int = 5) -> list[FaceBox]:
        boxes: list[FaceBox] = []
        if self.cascade is not None:
            rects = self.cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=6,
                minSize=(self.min_face, self.min_face))
            boxes = [FaceBox(int(x), int(y), int(w), int(h), "haar") for (x, y, w, h) in rects]
        if not boxes and self.hog is not None:
            # upsample once for small faces in small frames
            up = 1 if max(gray.shape) < 700 else 0
            for r in self.hog(gray, up):
                x, y = max(0, r.left()), max(0, r.top())
                w, h = r.right() - x, r.bottom() - y
                if w >= self.min_face * 0.8:
                    boxes.append(FaceBox(x, y, w, h, "hog"))
        boxes.sort(key=lambda b: b.w * b.h, reverse=True)
        return _nms(boxes)[:max_faces]


def _nms(boxes: list[FaceBox], thr: float = 0.3) -> list[FaceBox]:
    keep: list[FaceBox] = []
    for b in boxes:
        ok = True
        for k in keep:
            ix = max(0, min(b.x + b.w, k.x + k.w) - max(b.x, k.x))
            iy = max(0, min(b.y + b.h, k.y + k.h) - max(b.y, k.y))
            inter = ix * iy
            union = b.w * b.h + k.w * k.h - inter
            if union and inter / union > thr:
                ok = False
                break
        if ok:
            keep.append(b)
    return keep
