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
        rects = None
        if self.cascade is not None:
            rects = self.cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=6,
                minSize=(self.min_face, self.min_face))
            boxes = [FaceBox(int(x), int(y), int(w), int(h), "haar") for (x, y, w, h) in rects]
            if boxes and self.hog is not None:
                # The Haar cascade gives false positives on clothing and textures:
                # keep only boxes that dlib's HOG detector confirms in the same region.
                confirmed = [b for b in boxes if self._hog_confirms(gray, b)]
                if confirmed:
                    boxes = confirmed
                elif len(boxes) > 1:
                    boxes = []          # nothing confirmed: let the HOG search below decide
        if not boxes and self.hog is not None:
            # upsample once for small faces in small frames
            up = 1 if max(gray.shape) < 700 else 0
            for r in self.hog(gray, up):
                x, y = max(0, r.left()), max(0, r.top())
                w, h = r.right() - x, r.bottom() - y
                if w >= self.min_face * 0.8:
                    boxes.append(FaceBox(x, y, w, h, "hog"))
        if not boxes and self.cascade is not None and rects is not None and len(rects):
            r = max(rects, key=lambda r: r[2] * r[3])  # last resort: largest Haar box
            boxes = [FaceBox(int(r[0]), int(r[1]), int(r[2]), int(r[3]), "haar")]
        boxes.sort(key=lambda b: b.w * b.h, reverse=True)
        return _nms(boxes)[:max_faces]

    def _hog_confirms(self, gray: np.ndarray, b: "FaceBox") -> bool:
        """Run the HOG detector on a padded crop around b (rescaled so the face is ~120 px)."""
        pad = int(0.35 * b.w)
        x0, y0 = max(0, b.x - pad), max(0, b.y - pad)
        x1, y1 = min(gray.shape[1], b.x + b.w + pad), min(gray.shape[0], b.y + b.h + pad)
        crop = gray[y0:y1, x0:x1]
        if crop.size == 0:
            return False
        f = 120.0 / max(b.w, 1)
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * f)), max(1, int(crop.shape[0] * f))))
        bx, by, bw = (b.x - x0) * f, (b.y - y0) * f, b.w * f
        for r in self.hog(crop, 0):
            ix = max(0, min(bx + bw, r.right()) - max(bx, r.left()))
            iy = max(0, min(by + bw, r.bottom()) - max(by, r.top()))
            union = bw * bw + r.width() * r.height() - ix * iy
            if union and ix * iy / union > 0.25:
                return True
        return False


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
