"""Evaluate all trained models on the FER2013 test split and write models/metrics.json
(read by the web app's "Model Evaluation" page) plus figures in models/figures/.

    python -m training.evaluate

Reports
  * accuracy, macro / weighted precision, recall, F1 and per-class scores
  * confusion matrices
  * occlusion robustness: test images with the eye band, the mouth band or a
    random patch blanked out; landmarks are RE-DETECTED on the occluded image,
    so the geometric branch faces the same degradation it would in real use
  * CPU inference latency per face and parameter counts
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

import tensorflow as tf  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support)

from fer import models as M  # noqa: E402
from fer.landmarks import LandmarkDetector  # noqa: E402
from training.prepare_features import crop_features  # noqa: E402


def scores(y, p):
    pred = p.argmax(1)
    pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=range(config.NUM_CLASSES),
                                                      zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    _, _, wf, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(mp), "macro_recall": float(mr), "macro_f1": float(mf),
        "weighted_f1": float(wf),
        "per_class": {e: {"precision": float(pr[i]), "recall": float(rc[i]),
                          "f1": float(f1[i]), "support": int(sup[i])}
                      for i, e in enumerate(config.EMOTIONS)},
        "confusion": confusion_matrix(y, pred, labels=range(config.NUM_CLASSES)).tolist(),
    }


def occlude(img, kind, rng):
    o = img.copy()
    if kind == "eyes":
        o[12:24, :] = 128
    elif kind == "mouth":
        o[31:44, 8:40] = 128
    elif kind == "random":
        s = 18
        y0, x0 = rng.integers(0, 48 - s, 2)
        o[y0:y0 + s, x0:x0 + s] = 128
    return o


def latency(fn, n=50):
    fn()                                   # warm-up
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    return (time.perf_counter() - t0) * 1000 / n


def main():
    z = np.load(config.FEATURES_NPZ)
    sc = np.load(config.GEO_SCALER)
    mean, std = sc["mean"], sc["std"]
    te = z["split"] == 2
    X = z["X"][te][..., None].astype(np.float32)
    Graw, Q, y = z["G"][te], z["Q"][te][:, None].astype(np.float32), z["y"][te]

    def std_geo(G, Qv):
        Gs = (G - mean) / std
        Gs[Qv[:, 0] <= 0] = 0.0
        return Gs.astype(np.float32)

    G = std_geo(Graw, Q)
    nets = {}
    for name, build, path in (("cnn", M.build_cnn_only, config.CNN_WEIGHTS),
                              ("geometric", M.build_geometric_only, config.GEO_WEIGHTS),
                              ("fused", M.build_fused, config.FUSED_WEIGHTS)):
        if path.is_file():
            m = build()
            m.load_weights(str(path))
            nets[name] = m
    if not nets:
        sys.exit("No trained weights found in models/. Run training.train first.")

    def run(name, Xv, Gv, Qv):
        feeds = {"cnn": {"image": Xv}, "geometric": {"geometry": Gv},
                 "fused": {"image": Xv, "geometry": Gv, "quality": Qv}}[name]
        return nets[name].predict(feeds, batch_size=256, verbose=0)

    out = {"dataset": "FER2013", "split": "test (PrivateTest / test folder)",
           "test_samples": int(len(y)), "classes": config.EMOTIONS,
           "generated": datetime.now().isoformat(timespec="seconds"),
           "landmark_detection_rate": float(z["D"][te].mean()),
           "models": {}, "occlusion": {}}
    hist_path = config.MODELS_DIR / "training_history.json"
    hist = json.loads(hist_path.read_text()) if hist_path.is_file() else {}

    preds = {}
    for name in nets:
        p = run(name, X, G, Q)
        preds[name] = p
        s = scores(y, p)
        s["params"] = M.count_params(nets[name])
        one = {"image": X[:1], "geometry": G[:1], "quality": Q[:1]}
        keys = {"cnn": ["image"], "geometric": ["geometry"],
                "fused": ["image", "geometry", "quality"]}[name]
        feed = {k: tf.constant(one[k]) for k in keys}
        s["latency_ms_per_face"] = latency(lambda: nets[name](feed, training=False))
        if name in hist:
            s["train_seconds"] = hist[name].get("seconds")
        out["models"][name] = s
        print(f"{name:10s} acc={s['accuracy']:.4f}  macroF1={s['macro_f1']:.4f}  "
              f"params={s['params']:,}  {s['latency_ms_per_face']:.1f} ms/face")

    # ---- occlusion robustness (landmarks re-detected on the occluded crops) ----
    lm = LandmarkDetector(config.DLIB_PREDICTOR)
    raw_te = _raw_test_images()
    if lm.available and raw_te is not None:
        rng = np.random.default_rng(0)
        for kind in ("eyes", "mouth", "random"):
            feats = [crop_features(occlude(im, kind, rng), lm) for im in raw_te]
            Xo = np.stack([f[0] for f in feats])[..., None].astype(np.float32)
            Qo = np.array([[f[2]] for f in feats], np.float32)
            Go = std_geo(np.stack([f[1] for f in feats]), Qo)
            out["occlusion"][kind] = {n: float(accuracy_score(y, run(n, Xo, Go, Qo).argmax(1)))
                                      for n in nets}
            print("occlusion", kind, out["occlusion"][kind])

    config.METRICS_JSON.write_text(json.dumps(out, indent=2))
    _figures(out, y, preds)
    print("Wrote", config.METRICS_JSON)


def _raw_test_images():
    """Original (un-preprocessed) test crops, needed to re-run dlib after occlusion."""
    import argparse
    from training.dataset import load_fer2013
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    args, _ = ap.parse_known_args()
    if not args.data:
        print("(pass --data <fer2013> to also run the occlusion-robustness test)")
        return None
    X, _, s = load_fer2013(args.data)
    return X[s == 2]


def _figures(out, y, preds):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    fig_dir = config.MODELS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    titles = {"cnn": "CNN only", "geometric": "Geometric only", "fused": "Fused (proposed)"}
    for name, s in out["models"].items():
        cm = np.array(s["confusion"], float)
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.2, 4.6), dpi=150)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(len(cm)):
            for j in range(len(cm)):
                ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "#1b2a3a")
        ax.set_xticks(range(7), config.EMOTIONS, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(7), config.EMOTIONS, fontsize=8)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"{titles[name]} - accuracy {s['accuracy'] * 100:.1f}%", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / f"confusion_{name}.png")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=150)
    names = list(out["models"])
    w = 0.8 / len(names)
    for k, n in enumerate(names):
        v = [out["models"][n]["per_class"][e]["f1"] for e in config.EMOTIONS]
        ax.bar(np.arange(7) + (k - (len(names) - 1) / 2) * w, v, w, label=titles[n])
    ax.set_xticks(range(7), config.EMOTIONS)
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_dir / "per_class_f1.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
