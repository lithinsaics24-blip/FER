"""Unit tests for Modules 2-3 (no dlib / TensorFlow needed).

    python -m pytest tests -q        (or: python tests/test_geometry.py)
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fer import geometry  # noqa: E402
from fer.landmarks import head_pose, landmark_quality  # noqa: E402


def template_face(smile: float = 0.0) -> np.ndarray:
    """An approximate frontal 68-point face (pixels, ~200 px wide)."""
    p = np.zeros((68, 2))
    for i in range(17):                                    # jaw
        a = math.pi * (1.0 - i / 16)
        p[i] = [100 + 100 * math.cos(a), 95 + 105 * math.sin(a) * (1 if i in (0, 16) else 1)]
        p[i][1] = 95 + 105 * abs(math.sin(a)) ** 0.9 if 0 < i < 16 else 95
    for k, i in enumerate(range(17, 22)):                  # brows
        p[i] = [30 + 15 * k, 62 - 8 * math.sin(math.pi * k / 4)]
        p[i + 5] = [110 + 15 * k, 62 - 8 * math.sin(math.pi * k / 4)]
    for k, i in enumerate(range(27, 31)):                  # nose bridge
        p[i] = [100, 80 + 14 * k]
    for k, i in enumerate(range(31, 36)):                  # nostrils
        p[i] = [84 + 8 * k, 130 + (3 if k == 2 else 0)]
    eye = [(-15, 0), (-7, -6), (7, -6), (15, 0), (7, 6), (-7, 6)]
    for k, (dx, dy) in enumerate(eye):
        p[36 + k] = [60 + dx, 85 + dy]
        p[42 + k] = [140 + dx, 85 + dy]
    outer = [(-30, 0), (-18, -8), (-6, -11), (0, -10), (6, -11), (18, -8),
             (30, 0), (18, 10), (6, 13), (0, 13), (-6, 13), (-18, 10)]
    for k, (dx, dy) in enumerate(outer):
        p[48 + k] = [100 + dx * (1 + smile * 0.3), 160 + dy]
    p[48][1] -= smile * 10
    p[54][1] -= smile * 10
    inner = [(-22, 0), (-8, -4), (0, -4), (8, -4), (22, 0), (8, 4), (0, 4), (-8, 4)]
    for k, (dx, dy) in enumerate(inner):
        p[60 + k] = [100 + dx, 160 + dy]
    return p


def transform(p, ang_deg, scale, tx, ty):
    a = math.radians(ang_deg)
    R = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return (p @ R.T) * scale + [tx, ty]


def test_dimensions():
    vec, hc = geometry.extract(template_face())
    assert vec.shape == (geometry.GEO_DIM,) == (170,)
    assert set(hc) == set(geometry.HANDCRAFTED)
    assert np.all(np.isfinite(vec))


def test_invariance_to_translation_scale_roll():
    p = template_face()
    v0, _ = geometry.extract(p)
    v1, _ = geometry.extract(transform(p, 17, 2.7, 300, -40))
    assert np.allclose(v0, v1, atol=1e-4)


def test_distance_and_angle():
    assert geometry.distance((0, 0), (3, 4)) == 5
    assert abs(geometry.angle((1, 0), (0, 0), (0, 1)) - 90) < 1e-9
    assert abs(geometry.angle((1, 0), (0, 0), (-1, 0)) - 180) < 1e-9


def test_smile_changes_expected_features():
    _, neutral = geometry.extract(template_face(0.0))
    _, smile = geometry.extract(template_face(1.0))
    assert smile["D1_mouth_width"] > neutral["D1_mouth_width"]
    assert smile["corner_drop"] < neutral["corner_drop"]          # corners rise
    assert smile["smile_ratio"] > neutral["smile_ratio"]


def test_pose_and_quality():
    p = template_face()
    pose = head_pose(p)
    assert abs(pose["roll"]) < 1 and abs(pose["yaw"]) < 5
    assert abs(head_pose(transform(p, 20, 1, 0, 0))["roll"] - 20) < 0.5
    q_big = landmark_quality(p, face_px=200)
    q_small = landmark_quality(p, face_px=30)
    assert 0.8 <= q_big <= 1.0 and q_small < q_big
    assert landmark_quality(None, 100) == 0.0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("passed", name)
