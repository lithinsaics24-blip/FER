"""FER2013 loading.

Supports both public distributions of the dataset:
  * fer2013.csv  (columns: emotion, pixels, Usage)  -> Training / PublicTest / PrivateTest
  * image folders  <root>/train/<emotion>/*.png and <root>/test/<emotion>/*.png
    (the Kaggle "msambare/fer2013" layout). 10 % of train is held out as validation.

Returns uint8 images (N, 48, 48), int labels (N,) and split codes
(0 = train, 1 = validation, 2 = test).
"""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from config import EMOTIONS

FOLDER_NAMES = {e.lower(): i for i, e in enumerate(EMOTIONS)}
SPLIT_CODES = {"Training": 0, "PublicTest": 1, "PrivateTest": 2}


def load_csv(path: Path):
    X, y, s = [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            px = np.array(row["pixels"].split(), dtype=np.uint8)
            if px.size != 48 * 48:
                continue
            X.append(px.reshape(48, 48))
            y.append(int(row["emotion"]))
            s.append(SPLIT_CODES.get(row.get("Usage", "Training"), 0))
    return np.stack(X), np.array(y, np.int64), np.array(s, np.int64)


def _read_folder(root: Path):
    X, y = [], []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        label = FOLDER_NAMES.get(cls_dir.name.lower())
        if label is None:
            continue
        for img_path in sorted(cls_dir.iterdir()):
            if img_path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp"}:
                continue
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (48, 48):
                img = cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA)
            X.append(img)
            y.append(label)
    return X, y


def load_folders(root: Path, val_fraction: float = 0.10, seed: int = 42):
    Xtr, ytr = _read_folder(root / "train")
    Xte, yte = _read_folder(root / "test")
    if not Xtr or not Xte:
        raise FileNotFoundError(f"Expected {root}/train/<emotion>/ and {root}/test/<emotion>/")
    ytr = np.array(ytr)
    rng = np.random.default_rng(seed)
    split_tr = np.zeros(len(ytr), np.int64)
    for c in np.unique(ytr):            # stratified validation split
        idx = np.where(ytr == c)[0]
        rng.shuffle(idx)
        split_tr[idx[: int(len(idx) * val_fraction)]] = 1
    X = np.stack(Xtr + Xte)
    y = np.concatenate([ytr, np.array(yte)])
    s = np.concatenate([split_tr, np.full(len(yte), 2)])
    return X, y.astype(np.int64), s


def load_fer2013(path: str | Path):
    path = Path(path)
    if path.is_file() and path.suffix.lower() == ".csv":
        return load_csv(path)
    if path.is_dir():
        csvs = list(path.glob("*.csv"))
        if csvs:
            return load_csv(csvs[0])
        return load_folders(path)
    raise FileNotFoundError(f"FER2013 not found at {path}")
