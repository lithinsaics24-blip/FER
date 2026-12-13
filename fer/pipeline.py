"""End-to-end inference pipeline (Modules 1 -> 2 -> 3 -> 4 -> fusion -> output).

Degrades gracefully:
  * no landmark model  -> CNN-only prediction, geometric branch gated off (q = 0)
  * no trained weights -> detection, landmarks and geometric features are still
                          returned; the emotion fields are null.
"""
from __future__ import annotations

import os
import threading
import time

import numpy as np

import config
from fer import geometry
from fer.face_detection import FaceDetector, enhance, limit_size, to_gray
from fer.landmarks import CONTOURS, LandmarkDetector, head_pose, landmark_quality
from fer.preprocess import align_crop


class ModelBundle:
    """Loads whichever trained networks are available.

    Engine: NumPy (models/numpy_weights.npz, no TensorFlow needed) when that file
    exists, otherwise TensorFlow with the *.weights.h5 files. Set the environment
    variable FER_ENGINE=tensorflow or FER_ENGINE=numpy to force one.
    """

    def __init__(self):
        self.error = None
        self.engine = None
        self.cnn = self.geo = self.fused = None     # callables on NumPy arrays
        self.mean = self.std = None
        if config.GEO_SCALER.is_file():
            z = np.load(config.GEO_SCALER)
            self.mean, self.std = z["mean"].astype(np.float32), z["std"].astype(np.float32)
        want = os.environ.get("FER_ENGINE", "auto").lower()
        if want == "numpy" or (want == "auto" and config.NUMPY_WEIGHTS.is_file()):
            self._load_numpy()
        else:
            self._load_tensorflow()

    def _load_numpy(self):
        if not config.NUMPY_WEIGHTS.is_file():
            self.error = "models/numpy_weights.npz not found - run python -m training.export_numpy"
            return
        try:
            from fer import npmodels
            nets = npmodels.load(config.NUMPY_WEIGHTS)
        except Exception as e:
            self.error = f"Could not load NumPy weights: {e}"
            return
        self.engine = "numpy"
        if "cnn_only" in nets:
            self.cnn = nets["cnn_only"]
        if "geometric_only" in nets and self.mean is not None:
            self.geo = nets["geometric_only"]
        if "fused" in nets and self.mean is not None:
            self.fused = nets["fused"]

    def _load_tensorflow(self):
        try:
            import tensorflow as tf
            from fer import models as M
        except Exception as e:  # TensorFlow missing
            self.error = f"TensorFlow not available: {e}"
            return
        self.engine = "tensorflow"
        T = tf.convert_to_tensor
        try:
            if config.CNN_WEIGHTS.is_file():
                m = M.build_cnn_only()
                m.load_weights(str(config.CNN_WEIGHTS))
                self.cnn = lambda x, m=m: m({"image": T(x)}, training=False).numpy()
            if config.GEO_WEIGHTS.is_file() and self.mean is not None:
                m = M.build_geometric_only()
                m.load_weights(str(config.GEO_WEIGHTS))
                self.geo = lambda g, m=m: m({"geometry": T(g)}, training=False).numpy()
            if config.FUSED_WEIGHTS.is_file() and self.mean is not None:
                m = M.build_fused(explain=True)
                m.load_weights(str(config.FUSED_WEIGHTS))

                def fused(x, g, q, m=m):
                    p, a = m({"image": T(x), "geometry": T(g), "quality": T(q)}, training=False)
                    return p.numpy(), a.numpy()
                self.fused = fused
        except Exception as e:
            self.error = f"Could not load model weights: {e}"

    @property
    def loaded(self) -> dict:
        return {"cnn": self.cnn is not None, "geometric": self.geo is not None,
                "fused": self.fused is not None}

    def standardise(self, G: np.ndarray, Q: np.ndarray) -> np.ndarray:
        Gs = (G - self.mean) / self.std
        Gs[Q[:, 0] <= 0] = 0.0          # missing landmarks -> neutral (mean) vector
        return Gs.astype(np.float32)

    def predict(self, X: np.ndarray, G: np.ndarray, Q: np.ndarray) -> dict:
        """X (n,48,48,1) uint8->float, G (n,GEO_DIM), Q (n,1)."""
        out, t = {}, {}
        X = X.astype(np.float32)
        if self.cnn is not None:
            t0 = time.perf_counter()
            out["cnn"] = np.asarray(self.cnn(X))
            t["cnn"] = (time.perf_counter() - t0) * 1000
        if self.mean is not None and (self.geo is not None or self.fused is not None):
            Gs = self.standardise(G, Q)
            Qf = Q.astype(np.float32)
            if self.geo is not None:
                t0 = time.perf_counter()
                p = np.array(self.geo(Gs))
                p[Q[:, 0] <= 0] = np.nan       # undefined without landmarks
                out["geometric"] = p
                t["geometric"] = (time.perf_counter() - t0) * 1000
            if self.fused is not None:
                t0 = time.perf_counter()
                probs, att = self.fused(X, Gs, Qf)
                out["fused"] = np.asarray(probs)
                out["gate"] = np.asarray(att).mean(axis=1) * Q[:, 0]
                t["fused"] = (time.perf_counter() - t0) * 1000
        out["timing"] = t
        return out


def _probs(p) -> dict | None:
    if p is None or np.any(np.isnan(p)):
        return None
    return {e: round(float(v), 4) for e, v in zip(config.EMOTIONS, p)}


def _top(p) -> dict | None:
    if p is None or np.any(np.isnan(p)):
        return None
    i = int(np.argmax(p))
    return {"label": config.EMOTIONS[i], "confidence": round(float(p[i]), 4)}


class EmotionPipeline:
    def __init__(self):
        self.detector = FaceDetector(min_face=config.MIN_FACE_PX, verifier_model=config.YUNET_MODEL)
        self.landmarker = LandmarkDetector(config.DLIB_PREDICTOR)
        self.models = ModelBundle()
        self.lock = threading.Lock()

    def status(self) -> dict:
        return {
            "detector": self.detector.name,
            "detector_ready": self.detector.available,
            "landmarks_ready": self.landmarker.available,
            "models": self.models.loaded,
            "model_error": self.models.error,
            "engine": self.models.engine,
            "version": (os.environ.get("RENDER_GIT_COMMIT") or "local")[:7],
            "metrics_available": config.METRICS_JSON.is_file(),
            "emotions": config.EMOTIONS,
            "geo_dim": geometry.GEO_DIM,
            "contours": CONTOURS,
        }

    def analyze(self, bgr: np.ndarray, max_faces: int = config.MAX_FACES) -> dict:
        T = {}
        t_all = time.perf_counter()
        t0 = time.perf_counter()
        bgr, scale = limit_size(bgr)
        gray = to_gray(bgr)
        gray_eq = enhance(gray)
        T["preprocess"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        boxes = self.detector.detect(gray_eq, max_faces=max_faces)
        T["detection"] = (time.perf_counter() - t0) * 1000

        faces, X, G, Q = [], [], [], []
        T["landmarks"] = T["geometry"] = 0.0
        for b in boxes:
            box = b.as_list()
            t0 = time.perf_counter()
            pts = self.landmarker.from_box(gray, box) if self.landmarker.available else None
            T["landmarks"] += (time.perf_counter() - t0) * 1000

            t0 = time.perf_counter()
            if pts is not None:
                q = landmark_quality(pts, face_px=b.w, detected=True)
                vec, hc = geometry.extract(pts)
                pose = head_pose(pts)
            else:
                q, vec, hc, pose = 0.0, geometry.empty_vector(), None, None
            T["geometry"] += (time.perf_counter() - t0) * 1000

            X.append(align_crop(gray, box, pts)[..., None])
            G.append(vec)
            Q.append([q])
            inv = 1.0 / scale
            faces.append({
                "box": [round(v * inv, 1) for v in box],
                "detector": b.source,
                "landmarks": None if pts is None else (pts * inv).round(1).tolist(),
                "quality": q,
                "pose": pose,
                "features": None if hc is None else
                {k: round(float(hc[k]), 4) for k in geometry.UI_FEATURES},
            })

        if faces and any(self.models.loaded.values()):
            with self.lock:
                res = self.models.predict(np.stack(X), np.stack(G), np.array(Q, np.float32))
            T.update({f"model_{k}": v for k, v in res["timing"].items()})
            for i, f in enumerate(faces):
                per = {k: (res[k][i] if k in res else None) for k in ("cnn", "geometric", "fused")}
                f["branches"] = {k: {"top": _top(v), "probs": _probs(v)} for k, v in per.items()}
                main = next((k for k in ("fused", "cnn", "geometric") if _top(per[k])), None)
                f["primary_branch"] = main
                f["emotion"] = _top(per[main]) if main else None
                f["probs"] = _probs(per[main]) if main else None
                f["geo_weight"] = round(float(res["gate"][i]), 4) if "gate" in res else None
        else:
            for f in faces:
                f.update({"branches": None, "primary_branch": None, "emotion": None,
                          "probs": None, "geo_weight": None})

        T["total"] = (time.perf_counter() - t_all) * 1000
        return {
            "image_size": [int(round(bgr.shape[1] / scale)), int(round(bgr.shape[0] / scale))],
            "faces": faces,
            "timing_ms": {k: round(v, 2) for k, v in T.items()},
        }
