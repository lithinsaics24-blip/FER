"""Module 2 - Facial landmark detection (dlib 68-point shape predictor).

Index map (0-based, iBUG-300W convention used by dlib):
    jaw 0-16 | brows 17-26 | nose 27-35 | eyes 36-47 | mouth 48-67

Also provides
  * head-pose proxies (yaw / pitch / roll) computed from the landmarks, and
  * a landmark-quality score q in [0, 1] that the fusion network uses to
    decide how much to trust the geometric branch (occlusion / pose gap).
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

try:
    import dlib  # type: ignore
except Exception:  # pragma: no cover
    dlib = None

REGIONS = {
    "jaw": list(range(0, 17)),
    "right_brow": list(range(17, 22)),
    "left_brow": list(range(22, 27)),
    "nose": list(range(27, 36)),
    "right_eye": list(range(36, 42)),
    "left_eye": list(range(42, 48)),
    "mouth": list(range(48, 68)),
}

# Line segments used by the front-end to draw the landmark "mesh"
CONTOURS = [
    list(range(0, 17)), list(range(17, 22)), list(range(22, 27)),
    list(range(27, 31)), list(range(31, 36)),
    list(range(36, 42)) + [36], list(range(42, 48)) + [42],
    list(range(48, 60)) + [48], list(range(60, 68)) + [60],
]


class LandmarkDetector:
    def __init__(self, predictor_path: str | Path):
        self.path = Path(predictor_path)
        self.predictor = None
        self.detector = None
        if dlib is not None and self.path.is_file():
            self.predictor = dlib.shape_predictor(str(self.path))
            self.detector = dlib.get_frontal_face_detector()

    @property
    def available(self) -> bool:
        return self.predictor is not None

    def _shape(self, gray: np.ndarray, rect) -> np.ndarray:
        s = self.predictor(gray, rect)
        return np.array([[s.part(i).x, s.part(i).y] for i in range(68)], dtype=np.float32)

    def from_box(self, gray: np.ndarray, box) -> np.ndarray | None:
        """Landmarks for a face box (x, y, w, h) found by Module 1."""
        if not self.available:
            return None
        x, y, w, h = box
        rect = dlib.rectangle(int(x), int(y), int(x + w), int(y + h))
        return self._shape(gray, rect)

    def from_crop(self, crop: np.ndarray, upscale: int = 192) -> tuple[np.ndarray | None, bool]:
        """Landmarks for an already-cropped face such as a FER2013 48x48 image.

        The crop is upscaled, the dlib detector is tried first and, if it fails,
        the predictor is run on a box covering the crop. Returns (points in the
        upscaled frame, detected_flag)."""
        if not self.available:
            return None, False
        big = cv2.resize(crop, (upscale, upscale), interpolation=cv2.INTER_CUBIC)
        dets = self.detector(big, 0)
        if len(dets):
            r = max(dets, key=lambda d: d.width() * d.height())
            return self._shape(big, r), True
        m = int(upscale * 0.06)
        rect = dlib.rectangle(m, int(upscale * 0.12), upscale - m, upscale - 2)
        return self._shape(big, rect), False


def _d(a, b):
    return float(np.hypot(*(np.asarray(a) - np.asarray(b))))


def head_pose(pts: np.ndarray) -> dict:
    """Cheap head-pose proxies from 2-D landmarks (degrees, approximate)."""
    re, le = pts[36:42].mean(0), pts[42:48].mean(0)
    roll = math.degrees(math.atan2(le[1] - re[1], le[0] - re[0]))
    nose = pts[30]
    dl, dr = _d(nose, pts[0]), _d(nose, pts[16])
    yaw_ratio = (dl - dr) / max(dl + dr, 1e-6)          # -1 .. 1
    yaw = float(np.degrees(np.arcsin(np.clip(yaw_ratio * 1.6, -1, 1))))
    eye_mid = (re + le) / 2
    face_h = max(_d(eye_mid, pts[8]), 1e-6)
    pitch_ratio = _d(eye_mid, nose) / face_h            # ~0.38 when frontal
    pitch = float((pitch_ratio - 0.38) * 150)
    return {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1)}


def landmark_quality(pts: np.ndarray, face_px: float, detected: bool = True) -> float:
    """Heuristic reliability of the landmark fit, in [0, 1].

    Penalises small faces, strong yaw/roll and anatomically implausible
    shapes (typical of occlusion or a bad fit)."""
    if pts is None:
        return 0.0
    pose = head_pose(pts)
    size_f = float(np.clip(face_px / 90.0, 0.25, 1.0))
    yaw_f = 1.0 - float(np.clip((abs(pose["yaw"]) - 15) / 40.0, 0, 0.8))
    roll_f = 1.0 - float(np.clip((abs(pose["roll"]) - 20) / 40.0, 0, 0.6))
    jaw_w = max(_d(pts[0], pts[16]), 1e-6)
    iod = _d(pts[36:42].mean(0), pts[42:48].mean(0)) / jaw_w      # ~0.40-0.48
    mouth = _d(pts[48], pts[54]) / jaw_w                           # ~0.30-0.50
    plaus = 1.0
    plaus -= float(np.clip(abs(iod - 0.44) - 0.10, 0, 0.3)) * 2.0
    plaus -= float(np.clip(abs(mouth - 0.40) - 0.15, 0, 0.3)) * 2.0
    plaus = float(np.clip(plaus, 0.2, 1.0))
    q = size_f * yaw_f * roll_f * plaus * (1.0 if detected else 0.8)
    return round(float(np.clip(q, 0.0, 1.0)), 3)
