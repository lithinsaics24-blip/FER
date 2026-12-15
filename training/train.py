"""Train the three networks: CNN-only, geometric-only and the proposed fused model.

    python -m training.train                    # all three (default)
    python -m training.train --models fused     # only the fused model
    python -m training.train --epochs-cnn 40 --epochs-fused 20

Research-gap measures applied during training
  * class-balanced sample weights + label smoothing  -> minority classes
    (Disgust, Fear, Sad) are no longer swamped by Happy / Neutral
  * random erasing (synthetic occlusion) on the image branch
  * modality dropout: 15 % of samples have the geometric branch switched off
    (q = 0) so the fused model learns to fall back on appearance when
    landmarks are missing or unreliable
  * mirrored samples use landmarks re-detected on the mirrored image, so
    image and geometry stay consistent
  * the fused model is initialised from the two single-branch models and
    fine-tuned end-to-end (transfer between branches)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402

from fer import models as M  # noqa: E402

AUTOTUNE = tf.data.AUTOTUNE


def load_features():
    if not config.FEATURES_NPZ.is_file():
        sys.exit("Run first: python -m training.prepare_features --data <fer2013>")
    z = np.load(config.FEATURES_NPZ)
    d = {k: z[k] for k in z.files}
    tr = d["split"] == 0
    G_all = np.concatenate([d["G"][tr][d["Q"][tr] > 0], d["Gf"][tr][d["Qf"][tr] > 0]])
    mean = G_all.mean(0).astype(np.float32)
    std = (G_all.std(0) + 1e-6).astype(np.float32)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(config.GEO_SCALER, mean=mean, std=std)
    for t in ("", "f"):
        G = (d["G" + t] - mean) / std
        G[d["Q" + t] <= 0] = 0.0
        d["G" + t] = G.astype(np.float32)
    return d


def class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=config.NUM_CLASSES).astype(np.float64)
    w = (counts.sum() / (config.NUM_CLASSES * np.maximum(counts, 1))) ** 0.5  # sqrt-inverse
    return (w / w.mean()).astype(np.float32)


def random_erase(img, p=0.5):
    h = tf.random.uniform([], 8, 20, tf.int32)
    w = tf.random.uniform([], 8, 20, tf.int32)
    y0 = tf.random.uniform([], 0, config.IMG_SIZE - h, tf.int32)
    x0 = tf.random.uniform([], 0, config.IMG_SIZE - w, tf.int32)
    mask = tf.pad(tf.ones([h, w]), [[y0, config.IMG_SIZE - y0 - h], [x0, config.IMG_SIZE - x0 - w]])
    mask = mask[..., None]
    fill = tf.random.uniform([], 0.0, 255.0)
    erased = img * (1.0 - mask) + fill * mask
    return tf.where(tf.random.uniform([]) < p, erased, img)


def make_dataset(d, split_code, keys, batch, train, cw):
    idx = np.where(d["split"] == split_code)[0]
    X = tf.constant(np.stack([d["X"][idx], d["Xf"][idx]], 1))            # (n,2,48,48)
    G = tf.constant(np.stack([d["G"][idx], d["Gf"][idx]], 1))            # (n,2,GEO)
    Q = tf.constant(np.stack([d["Q"][idx], d["Qf"][idx]], 1))            # (n,2)
    y = d["y"][idx]
    Y = tf.constant(keras.utils.to_categorical(y, config.NUM_CLASSES).astype(np.float32))
    W = tf.constant(cw[y] if train else np.ones(len(y), np.float32))
    needs_geo = "geometry" in keys

    def fn(i):
        f = tf.cast(tf.random.uniform([]) < 0.5, tf.int32) if train else tf.constant(0)
        img = tf.cast(X[i, f], tf.float32)[..., None]
        geo = G[i, f]
        q = tf.reshape(Q[i, f], [1])
        if train:
            img = random_erase(img)
            if needs_geo and "quality" in keys:   # modality dropout (fused only)
                drop = tf.random.uniform([]) < 0.15
                geo = tf.where(drop, tf.zeros_like(geo), geo)
                q = tf.where(drop, tf.zeros_like(q), q)
        feats = {"image": img, "geometry": geo, "quality": q}
        return {k: feats[k] for k in keys}, Y[i], W[i]

    ds = tf.data.Dataset.from_tensor_slices(tf.range(len(idx)))
    if train:
        ds = ds.shuffle(len(idx), reshuffle_each_iteration=True)
    return ds.map(fn, num_parallel_calls=AUTOTUNE).batch(batch).prefetch(AUTOTUNE)


def fit(model, d, keys, epochs, lr, batch, cw, out_path, patience):
    model.compile(optimizer=keras.optimizers.Adam(lr),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                  metrics=["accuracy"])
    tr = make_dataset(d, 0, keys, batch, True, cw)
    va = make_dataset(d, 1, keys, batch, False, cw)
    cbs = [
        keras.callbacks.ModelCheckpoint(str(out_path), monitor="val_accuracy",
                                        save_best_only=True, save_weights_only=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=max(2, patience // 3), min_lr=1e-6, verbose=1),
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=patience,
                                      restore_best_weights=True, verbose=1),
    ]
    t0 = time.time()
    h = model.fit(tr, validation_data=va, epochs=epochs, callbacks=cbs, verbose=2)
    model.save_weights(str(out_path))
    hist = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    return hist, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="cnn,geometric,fused")
    ap.add_argument("--epochs-cnn", type=int, default=60)
    ap.add_argument("--epochs-geo", type=int, default=80)
    ap.add_argument("--epochs-fused", type=int, default=25)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true",
                    help="continue from the existing CNN-only / geometric-only weights "
                         "(the fused model is always re-initialised from them)")
    ap.add_argument("--lr-cnn", type=float, default=None, help="default 1e-3, or 5e-4 with --resume")
    ap.add_argument("--lr-geo", type=float, default=None, help="default 1e-3, or 5e-4 with --resume")
    ap.add_argument("--lr-fused", type=float, default=3e-4)
    args = ap.parse_args()
    keras.utils.set_random_seed(args.seed)
    todo = set(args.models.split(","))

    d = load_features()
    cw = class_weights(d["y"][d["split"] == 0])
    print("Class weights:", dict(zip(config.EMOTIONS, np.round(cw, 2))))
    log_path = config.MODELS_DIR / "training_history.json"
    log = json.loads(log_path.read_text()) if log_path.is_file() else {}
    lr_cnn = args.lr_cnn or (5e-4 if args.resume else 1e-3)
    lr_geo = args.lr_geo or (5e-4 if args.resume else 1e-3)

    def record(key, hist, secs, params):
        """Store the run; with --resume, append to the earlier history."""
        prev = log.get(key) if args.resume else None
        if prev:
            hist = {k: prev["history"].get(k, []) + v for k, v in hist.items()}
            secs += prev.get("seconds", 0)
        log[key] = {"history": hist, "seconds": secs, "params": params}

    def maybe_resume(m, path):
        if args.resume and path.is_file():
            m.load_weights(str(path))
            print("  resumed from", path.name)

    if "cnn" in todo:
        print("\n=== [1/3] CNN-only (appearance branch) ===")
        m = M.build_cnn_only()
        maybe_resume(m, config.CNN_WEIGHTS)
        m.summary()
        hist, secs = fit(m, d, ["image"], args.epochs_cnn, lr_cnn, args.batch, cw,
                         config.CNN_WEIGHTS, patience=12)
        record("cnn", hist, secs, M.count_params(m))

    if "geometric" in todo:
        print("\n=== [2/3] Geometric-only (landmark branch) ===")
        m = M.build_geometric_only()
        maybe_resume(m, config.GEO_WEIGHTS)
        hist, secs = fit(m, d, ["geometry"], args.epochs_geo, lr_geo, args.batch, cw,
                         config.GEO_WEIGHTS, patience=15)
        record("geometric", hist, secs, M.count_params(m))

    if "fused" in todo:
        print("\n=== [3/3] Fused CNN + geometric (proposed) ===")
        m = M.build_fused()
        if config.CNN_WEIGHTS.is_file():
            src = M.build_cnn_only()
            src.load_weights(str(config.CNN_WEIGHTS))
            m.get_layer("cnn_encoder").set_weights(src.get_layer("cnn_encoder").get_weights())
            print("  initialised appearance branch from CNN-only weights")
        if config.GEO_WEIGHTS.is_file():
            src = M.build_geometric_only()
            src.load_weights(str(config.GEO_WEIGHTS))
            m.get_layer("geo_encoder").set_weights(src.get_layer("geo_encoder").get_weights())
            print("  initialised geometric branch from geometric-only weights")
        m.summary()
        hist, secs = fit(m, d, ["image", "geometry", "quality"], args.epochs_fused, args.lr_fused,
                         args.batch, cw, config.FUSED_WEIGHTS, patience=8)
        log["fused"] = {"history": hist, "seconds": secs, "params": M.count_params(m)}

    log_path.write_text(json.dumps(log))
    from training.export_numpy import export
    exported = export()
    if exported:
        print("Exported", ", ".join(exported), "for the TensorFlow-free server ->", config.NUMPY_WEIGHTS)
    print("\nDone. Weights in", config.MODELS_DIR, "- now run: python -m training.evaluate")


if __name__ == "__main__":
    main()
