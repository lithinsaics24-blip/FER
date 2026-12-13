"""Pre-compute landmarks + geometric features for FER2013 (original and mirrored).

    python -m training.prepare_features --data path/to/fer2013.csv   (or folder)

Output: data/fer_features.npz with
    X, Xf   preprocessed 48x48 images (original / horizontally flipped)
    G, Gf   geometric feature vectors (raw, not standardised)
    Q, Qf   landmark-quality scores
    y, split
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from fer import geometry  # noqa: E402
from fer.landmarks import LandmarkDetector, landmark_quality  # noqa: E402
from fer.preprocess import prep_face  # noqa: E402
from training.dataset import load_fer2013  # noqa: E402

_LM: LandmarkDetector | None = None


def _init():
    global _LM
    _LM = LandmarkDetector(config.DLIB_PREDICTOR)


def crop_features(img48: np.ndarray, lm: LandmarkDetector):
    """(preprocessed image, geometric vector, quality, detected) for one FER crop."""
    pts, detected = lm.from_crop(img48, upscale=config.LANDMARK_UPSCALE)
    if pts is None:
        return prep_face(img48), geometry.empty_vector(), 0.0, False
    vec, _ = geometry.extract(pts)
    face_px = float(np.hypot(*(pts[16] - pts[0])))
    q = landmark_quality(pts, face_px=face_px, detected=detected)
    return prep_face(img48), vec, q, detected


def _work(img48: np.ndarray):
    a = crop_features(img48, _LM)
    b = crop_features(cv2.flip(img48, 1), _LM)
    return a, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="fer2013.csv or dataset folder")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N images")
    args = ap.parse_args()

    if not config.DLIB_PREDICTOR.is_file():
        sys.exit("dlib landmark model missing - run: python download_models.py")

    X, y, split = load_fer2013(args.data)
    if args.limit:
        X, y, split = X[: args.limit], y[: args.limit], split[: args.limit]
    print(f"Loaded {len(X)} images  (train {np.sum(split == 0)}, val {np.sum(split == 1)}, "
          f"test {np.sum(split == 2)})")

    t0 = time.time()
    with Pool(args.workers, initializer=_init) as pool:
        res = []
        for i, r in enumerate(pool.imap(_work, list(X), chunksize=64)):
            res.append(r)
            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(X)}  ({time.time() - t0:.0f}s)")
    out = {}
    for tag, j in (("", 0), ("f", 1)):
        out["X" + tag] = np.stack([r[j][0] for r in res]).astype(np.uint8)
        out["G" + tag] = np.stack([r[j][1] for r in res]).astype(np.float32)
        out["Q" + tag] = np.array([r[j][2] for r in res], np.float32)
        out["D" + tag] = np.array([r[j][3] for r in res], bool)
    out["y"], out["split"] = y, split
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(config.FEATURES_NPZ, **out)
    print(f"dlib face detection rate on crops: {out['D'].mean() * 100:.1f}% "
          f"(fallback box used otherwise)")
    print(f"Saved {config.FEATURES_NPZ}  in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
