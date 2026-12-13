"""Module 4 - CNN-based emotion recognition and the proposed CNN + geometric fusion.

Three networks are defined so the contribution of geometry can be measured:

  cnn_only        image (48x48x1) -> lightweight CNN -> softmax(7)
  geometric_only  geometric vector (170) -> MLP -> softmax(7)
  fused           image + geometry + landmark quality
                    CNN embedding (256) ----------------------------.
                    geometric embedding (64) -> attention gate x q --> concat -> dense -> softmax(7)

The attention gate (sigmoid, one weight per geometric feature) is conditioned
on both embeddings and on the landmark-quality score q, so when landmarks are
unreliable (occlusion, strong pose, tiny face) the network leans on the
appearance branch, and vice-versa when the image is ambiguous.

Architectures are rebuilt from this file and only weights are stored
(`*.weights.h5`), which keeps loading robust across TensorFlow versions.
"""
from __future__ import annotations

import numpy as np

from config import IMG_SIZE, NUM_CLASSES
from fer.geometry import GEO_DIM

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers, regularizers  # noqa: E402

L2 = regularizers.l2(1e-4)


def _conv_block(x, filters: int, name: str, drop: float):
    for i in (1, 2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          kernel_regularizer=L2, name=f"{name}_conv{i}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    x = layers.MaxPooling2D(2, name=f"{name}_pool")(x)
    return layers.Dropout(drop, name=f"{name}_drop")(x)


def build_cnn_encoder() -> keras.Model:
    """Lightweight CNN (~1.2 M parameters) -> 256-d appearance embedding."""
    inp = keras.Input((IMG_SIZE, IMG_SIZE, 1), name="image")
    x = layers.Rescaling(1.0 / 255, name="rescale")(inp)
    # Geometry-consistent augmentation (active only while training).
    # Horizontal flips are done in the data pipeline so landmarks stay in sync.
    x = layers.RandomRotation(0.04, fill_mode="nearest", name="aug_rot")(x)
    x = layers.RandomZoom(0.10, fill_mode="nearest", name="aug_zoom")(x)
    x = layers.RandomTranslation(0.08, 0.08, fill_mode="nearest", name="aug_shift")(x)
    x = _conv_block(x, 32, "b1", 0.20)
    x = _conv_block(x, 64, "b2", 0.25)
    x = _conv_block(x, 128, "b3", 0.30)
    x = _conv_block(x, 256, "b4", 0.35)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", kernel_regularizer=L2, name="cnn_embed")(x)
    x = layers.Dropout(0.4, name="cnn_embed_drop")(x)
    return keras.Model(inp, x, name="cnn_encoder")


def build_geo_encoder() -> keras.Model:
    """MLP over standardised distances, angles and normalised coordinates."""
    inp = keras.Input((GEO_DIM,), name="geometry")
    x = layers.GaussianNoise(0.05, name="geo_noise")(inp)   # landmark jitter robustness
    x = layers.Dense(256, kernel_regularizer=L2, name="geo_fc1")(x)
    x = layers.BatchNormalization(name="geo_bn1")(x)
    x = layers.Activation("relu", name="geo_relu1")(x)
    x = layers.Dropout(0.3, name="geo_drop1")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=L2, name="geo_fc2")(x)
    x = layers.Dropout(0.3, name="geo_drop2")(x)
    x = layers.Dense(64, activation="relu", name="geo_embed")(x)
    return keras.Model(inp, x, name="geo_encoder")


def build_cnn_only() -> keras.Model:
    img = keras.Input((IMG_SIZE, IMG_SIZE, 1), name="image")
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="emotion")(build_cnn_encoder()(img))
    return keras.Model({"image": img}, out, name="cnn_only")


def build_geometric_only() -> keras.Model:
    geo = keras.Input((GEO_DIM,), name="geometry")
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="emotion")(build_geo_encoder()(geo))
    return keras.Model({"geometry": geo}, out, name="geometric_only")


@keras.utils.register_keras_serializable(package="fer")
class QualityGate(layers.Layer):
    """geo_embedding * attention * q  (q broadcast over the feature axis)."""

    def call(self, inputs):
        g, a, q = inputs
        return g * a * q

    def compute_output_shape(self, input_shape):
        return input_shape[0]


def build_fused(explain: bool = False) -> keras.Model:
    """explain=True adds the attention weights as a second output (same layers,
    so the same weights file loads into either variant)."""
    img = keras.Input((IMG_SIZE, IMG_SIZE, 1), name="image")
    geo = keras.Input((GEO_DIM,), name="geometry")
    q = keras.Input((1,), name="quality")
    cnn_enc, geo_enc = build_cnn_encoder(), build_geo_encoder()
    c = cnn_enc(img)
    g = geo_enc(geo)
    gate_in = layers.Concatenate(name="gate_input")([c, g, q])
    att = layers.Dense(64, activation="sigmoid", name="geo_attention")(gate_in)
    g_att = QualityGate(name="quality_gate")([g, att, q])
    h = layers.Concatenate(name="fusion")([c, g_att])
    h = layers.Dense(128, activation="relu", kernel_regularizer=L2, name="fusion_fc")(h)
    h = layers.Dropout(0.4, name="fusion_drop")(h)
    out = layers.Dense(NUM_CLASSES, activation="softmax", name="emotion")(h)
    inputs = {"image": img, "geometry": geo, "quality": q}
    if explain:
        return keras.Model(inputs, [out, att], name="fused")
    return keras.Model(inputs, out, name="fused")


def count_params(model: keras.Model) -> int:
    return int(sum(int(np.prod(w.shape)) for w in model.trainable_weights))
