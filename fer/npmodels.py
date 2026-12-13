"""TensorFlow-free inference for the three networks in fer/models.py.

The trained Keras weights are exported once (training/export_numpy.py, run
automatically at the end of training/train.py) to models/numpy_weights.npz.
This module rebuilds the same forward pass with NumPy only, so the web server
can run in ~250 MB of RAM (e.g. Render's free plan) without TensorFlow.

Only inference-time behaviour is reproduced: rescaling, conv + batch-norm
(moving statistics), ReLU, max-pooling, global average pooling, dense layers,
the sigmoid attention gate and the quality gate. Augmentation, dropout and
Gaussian-noise layers are identity at inference and are skipped.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

CNN_BLOCKS = ("b1", "b2", "b3", "b4")


def _relu(x):
    return np.maximum(x, 0.0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def _conv3x3_same(x: np.ndarray, k: np.ndarray, b: np.ndarray) -> np.ndarray:
    """x (n,h,w,c), k (3,3,c,f) -> (n,h,w,f); stride 1, 'same' padding."""
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    win = np.lib.stride_tricks.sliding_window_view(xp, (3, 3), axis=(1, 2))  # n,h,w,c,3,3
    return np.einsum("nhwcij,ijcf->nhwf", win, k, optimize=True) + b


def _maxpool2(x: np.ndarray) -> np.ndarray:
    n, h, w, c = x.shape
    h2, w2 = h // 2, w // 2
    return x[:, :h2 * 2, :w2 * 2].reshape(n, h2, 2, w2, 2, c).max(axis=(2, 4))


class _Weights:
    def __init__(self, z, net: str):
        self.z, self.net = z, net

    def has(self, layer: str) -> bool:
        return f"{self.net}/{layer}/0" in self.z

    def get(self, layer: str, i: int) -> np.ndarray:
        return self.z[f"{self.net}/{layer}/{i}"].astype(np.float32)

    def dense(self, layer: str):
        return self.get(layer, 0), self.get(layer, 1)

    def bn(self, layer: str):
        """Batch norm as y = x * scale + shift."""
        gamma, beta, mean, var = (self.get(layer, i) for i in range(4))
        eps = float(self.z.get(f"{self.net}/{layer}/epsilon", 1e-3))
        scale = gamma / np.sqrt(var + eps)
        return scale, beta - mean * scale


class _CNNEncoder:
    def __init__(self, w: _Weights):
        self.convs = []
        for blk in CNN_BLOCKS:
            for i in (1, 2):
                k = w.get(f"{blk}_conv{i}", 0)
                scale, shift = w.bn(f"{blk}_bn{i}")
                self.convs.append((k * scale, shift))      # fold BN into the conv
        self.embed = w.dense("cnn_embed")

    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = img.astype(np.float32) / 255.0
        for i, (k, b) in enumerate(self.convs):
            x = _relu(_conv3x3_same(x, k, b))
            if i % 2 == 1:
                x = _maxpool2(x)
        x = x.mean(axis=(1, 2))
        k, b = self.embed
        return _relu(x @ k + b)


class _GeoEncoder:
    def __init__(self, w: _Weights):
        k, b = w.dense("geo_fc1")
        scale, shift = w.bn("geo_bn1")
        self.fc1 = (k * scale, b * scale + shift)
        self.fc2 = w.dense("geo_fc2")
        self.embed = w.dense("geo_embed")

    def __call__(self, g: np.ndarray) -> np.ndarray:
        x = g.astype(np.float32)
        for k, b in (self.fc1, self.fc2, self.embed):
            x = _relu(x @ k + b)
        return x


class CNNOnly:
    def __init__(self, w: _Weights):
        self.enc, self.out = _CNNEncoder(w), w.dense("emotion")

    def __call__(self, image):
        k, b = self.out
        return _softmax(self.enc(image) @ k + b)


class GeometricOnly:
    def __init__(self, w: _Weights):
        self.enc, self.out = _GeoEncoder(w), w.dense("emotion")

    def __call__(self, geometry):
        k, b = self.out
        return _softmax(self.enc(geometry) @ k + b)


class Fused:
    """Returns (probabilities, attention weights) like build_fused(explain=True)."""

    def __init__(self, w: _Weights):
        self.cnn, self.geo = _CNNEncoder(w), _GeoEncoder(w)
        self.att = w.dense("geo_attention")
        self.fc = w.dense("fusion_fc")
        self.out = w.dense("emotion")

    def __call__(self, image, geometry, quality):
        q = quality.astype(np.float32).reshape(-1, 1)
        c, g = self.cnn(image), self.geo(geometry)
        k, b = self.att
        att = _sigmoid(np.concatenate([c, g, q], axis=1) @ k + b)
        h = np.concatenate([c, g * att * q], axis=1)
        k, b = self.fc
        h = _relu(h @ k + b)
        k, b = self.out
        return _softmax(h @ k + b), att


def load(path: Path) -> dict:
    """Load whichever networks are present in the exported .npz file."""
    z = dict(np.load(path))
    nets = {}
    for name, cls, probe in (("cnn_only", CNNOnly, "b1_conv1"),
                             ("geometric_only", GeometricOnly, "geo_fc1"),
                             ("fused", Fused, "geo_attention")):
        w = _Weights(z, name)
        if w.has(probe):
            nets[name] = cls(w)
    return nets
