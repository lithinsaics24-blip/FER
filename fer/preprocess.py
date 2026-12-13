"""Shared face preprocessing so that training and inference see identical inputs."""
from __future__ import annotations

import math

import cv2
import numpy as np

from config import IMG_SIZE

_CLAHE_SMALL = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


def prep_face(gray_crop: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Resize to size x size and apply CLAHE. Returns uint8 (size, size)."""
    if gray_crop.shape[:2] != (size, size):
        interp = cv2.INTER_AREA if gray_crop.shape[0] > size else cv2.INTER_CUBIC
        gray_crop = cv2.resize(gray_crop, (size, size), interpolation=interp)
    return _CLAHE_SMALL.apply(gray_crop)


def align_crop(gray: np.ndarray, box, pts: np.ndarray | None, size: int = IMG_SIZE) -> np.ndarray:
    """Crop the face; if landmarks are present first undo in-plane roll so the
    eye line is horizontal (alignment improves robustness to head tilt)."""
    x, y, w, h = box
    cx, cy = x + w / 2.0, y + h / 2.0
    side = max(w, h)
    if pts is not None:
        re, le = pts[36:42].mean(0), pts[42:48].mean(0)
        ang = math.degrees(math.atan2(le[1] - re[1], le[0] - re[0]))
        if abs(ang) > 2.0:
            M = cv2.getRotationMatrix2D((float(cx), float(cy)), ang, 1.0)
            gray = cv2.warpAffine(gray, M, (gray.shape[1], gray.shape[0]),
                                  flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
    x1, y1 = x0 + int(side), y0 + int(side)
    H, W = gray.shape[:2]
    pad = max(0, -x0, -y0, x1 - W, y1 - H)
    if pad:
        gray = cv2.copyMakeBorder(gray, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
    return prep_face(gray[y0:y1, x0:x1], size)
