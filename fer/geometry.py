"""Module 3 - Geometric feature extraction from the 68 landmarks.

Steps
 1. Pose normalisation: the landmarks are rotated so the eye line is
    horizontal (removes in-plane roll), centred on the eye mid-point and
    scaled by the face width (distance between jaw points 0 and 16).
 2. Hand-crafted distances  d = sqrt((x2-x1)^2 + (y2-y1)^2)
 3. Hand-crafted angles     theta = arccos(u.v / |u||v|), u = P1-P2, v = P3-P2
 4. The normalised (x, y) of all 68 points are appended, giving the
    feature vector consumed by the geometric branch of the network.

Because every value is translation-, scale- and roll-invariant the same
features are valid for a 48x48 FER2013 crop and a 1280x720 webcam frame.
"""
from __future__ import annotations

import math

import numpy as np

# name -> (description, kind)
FEATURE_INFO: dict[str, tuple[str, str]] = {
    "D1_mouth_width":       ("Mouth width (48-54)", "distance"),
    "D2_mouth_open":        ("Outer mouth opening (51-57)", "distance"),
    "D2i_inner_mouth_open": ("Inner mouth opening (62-66)", "distance"),
    "D3r_eye_open":         ("Right eye opening (37-41, 38-40)", "distance"),
    "D3l_eye_open":         ("Left eye opening (43-47, 44-46)", "distance"),
    "D4r_brow_eye":         ("Right brow-eye (19-37)", "distance"),
    "D4l_brow_eye":         ("Left brow-eye (24-44)", "distance"),
    "D5r_inner_brow_eye":   ("Right inner brow-eye (21-39)", "distance"),
    "D5l_inner_brow_eye":   ("Left inner brow-eye (22-42)", "distance"),
    "D6_brow_gap":          ("Inner brow gap (21-22)", "distance"),
    "D7_nose_mouth":        ("Nose-upper lip (33-51)", "distance"),
    "D8_chin_mouth":        ("Lower lip-chin (57-8)", "distance"),
    "D9_nostril_width":     ("Nostril width (31-35)", "distance"),
    "D10_face_height":      ("Nose bridge-chin (27-8)", "distance"),
    "EAR_r":                ("Right eye aspect ratio", "ratio"),
    "EAR_l":                ("Left eye aspect ratio", "ratio"),
    "MAR":                  ("Mouth aspect ratio (inner)", "ratio"),
    "smile_ratio":          ("Mouth width / inter-ocular distance", "ratio"),
    "corner_drop":          ("Mouth-corner height vs lip centre", "distance"),
    "corner_nose_v":        ("Mouth-corner to nose-tip vertical", "distance"),
    "brow_raise_r":         ("Right brow height above eye", "distance"),
    "brow_raise_l":         ("Left brow height above eye", "distance"),
    "eye_asym":             ("Eye-opening asymmetry", "ratio"),
    "brow_asym":            ("Brow-height asymmetry", "distance"),
    "T1_upper_lip_angle":   ("Lip angle 48-51-54 (theta)", "angle"),
    "T2_lower_lip_angle":   ("Lower lip angle 48-57-54", "angle"),
    "T3r_corner_angle":     ("Right lip-corner opening 49-48-59", "angle"),
    "T3l_corner_angle":     ("Left lip-corner opening 53-54-55", "angle"),
    "T4r_brow_arch":        ("Right brow arch 17-19-21", "angle"),
    "T4l_brow_arch":        ("Left brow arch 22-24-26", "angle"),
    "T5r_brow_slope":       ("Right brow slope (inner end raised +)", "angle"),
    "T5l_brow_slope":       ("Left brow slope (inner end raised +)", "angle"),
    "T6_nose_wing":         ("Nose wing angle 31-33-35", "angle"),
    "T7_jaw_angle":         ("Jaw angle 4-8-12", "angle"),
}
HANDCRAFTED = list(FEATURE_INFO.keys())
N_HANDCRAFTED = len(HANDCRAFTED)
N_COORDS = 68 * 2
GEO_DIM = N_HANDCRAFTED + N_COORDS          # 34 + 136 = 170

# Features shown in the UI (the ones introduced in the design review)
UI_FEATURES = ["D1_mouth_width", "D2_mouth_open", "D3r_eye_open", "D4r_brow_eye",
               "T1_upper_lip_angle", "MAR", "EAR_r", "smile_ratio",
               "corner_drop", "D6_brow_gap", "T5r_brow_slope", "brow_raise_r"]


def distance(p1, p2) -> float:
    return float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))


def angle(p1, p2, p3) -> float:
    """Angle at p2 (degrees) between u = p1-p2 and v = p3-p2."""
    u = np.asarray(p1, float) - np.asarray(p2, float)
    v = np.asarray(p3, float) - np.asarray(p2, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-9 or nv < 1e-9:
        return 0.0
    c = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
    return math.degrees(math.acos(c))


def normalise(pts: np.ndarray) -> np.ndarray:
    """Rotate (eye line horizontal), centre (eye mid-point), scale (face width)."""
    pts = np.asarray(pts, dtype=np.float64)
    re, le = pts[36:42].mean(0), pts[42:48].mean(0)
    mid = (re + le) / 2.0
    a = math.atan2(le[1] - re[1], le[0] - re[0])
    c, s = math.cos(-a), math.sin(-a)
    R = np.array([[c, -s], [s, c]])
    p = (pts - mid) @ R.T
    w = distance(p[0], p[16])
    if w < 1e-6:
        w = 1.0
    return p / w


def _slope_up(outer, inner) -> float:
    """Elevation (deg) of the inner brow end relative to the outer end (y down)."""
    return math.degrees(math.atan2(outer[1] - inner[1], abs(inner[0] - outer[0]) + 1e-9))


def handcrafted(p: np.ndarray) -> dict[str, float]:
    """All hand-crafted features from *normalised* landmarks p (68x2)."""
    d = distance
    eye_r = (d(p[37], p[41]) + d(p[38], p[40])) / 2
    eye_l = (d(p[43], p[47]) + d(p[44], p[46])) / 2
    ear_r = eye_r / max(d(p[36], p[39]), 1e-6)
    ear_l = eye_l / max(d(p[42], p[45]), 1e-6)
    mar = d(p[62], p[66]) / max(d(p[60], p[64]), 1e-6)
    iod = d(p[36:42].mean(0), p[42:48].mean(0))
    lip_mid_y = (p[51][1] + p[57][1]) / 2
    corner_y = (p[48][1] + p[54][1]) / 2
    brow_r = p[36:42].mean(0)[1] - p[17:22].mean(0)[1]
    brow_l = p[42:48].mean(0)[1] - p[22:27].mean(0)[1]
    f = {
        "D1_mouth_width": d(p[48], p[54]),
        "D2_mouth_open": d(p[51], p[57]),
        "D2i_inner_mouth_open": d(p[62], p[66]),
        "D3r_eye_open": eye_r,
        "D3l_eye_open": eye_l,
        "D4r_brow_eye": d(p[19], p[37]),
        "D4l_brow_eye": d(p[24], p[44]),
        "D5r_inner_brow_eye": d(p[21], p[39]),
        "D5l_inner_brow_eye": d(p[22], p[42]),
        "D6_brow_gap": d(p[21], p[22]),
        "D7_nose_mouth": d(p[33], p[51]),
        "D8_chin_mouth": d(p[57], p[8]),
        "D9_nostril_width": d(p[31], p[35]),
        "D10_face_height": d(p[27], p[8]),
        "EAR_r": ear_r,
        "EAR_l": ear_l,
        "MAR": mar,
        "smile_ratio": d(p[48], p[54]) / max(iod, 1e-6),
        "corner_drop": corner_y - lip_mid_y,
        "corner_nose_v": corner_y - p[33][1],
        "brow_raise_r": brow_r,
        "brow_raise_l": brow_l,
        "eye_asym": abs(ear_r - ear_l),
        "brow_asym": abs(brow_r - brow_l),
        "T1_upper_lip_angle": angle(p[48], p[51], p[54]),
        "T2_lower_lip_angle": angle(p[48], p[57], p[54]),
        "T3r_corner_angle": angle(p[49], p[48], p[59]),
        "T3l_corner_angle": angle(p[53], p[54], p[55]),
        "T4r_brow_arch": angle(p[17], p[19], p[21]),
        "T4l_brow_arch": angle(p[22], p[24], p[26]),
        "T5r_brow_slope": _slope_up(p[17], p[21]),
        "T5l_brow_slope": _slope_up(p[26], p[22]),
        "T6_nose_wing": angle(p[31], p[33], p[35]),
        "T7_jaw_angle": angle(p[4], p[8], p[12]),
    }
    return f


def extract(pts: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Full geometric feature vector (GEO_DIM,) and the named hand-crafted dict."""
    p = normalise(pts)
    hc = handcrafted(p)
    vec = np.concatenate([np.array([hc[k] for k in HANDCRAFTED], dtype=np.float32),
                          p.astype(np.float32).reshape(-1)])
    # angles are in degrees; bring them to ~unit range before standardisation
    for i, k in enumerate(HANDCRAFTED):
        if FEATURE_INFO[k][1] == "angle":
            vec[i] /= 180.0
    return vec, hc


def empty_vector() -> np.ndarray:
    return np.zeros(GEO_DIM, dtype=np.float32)
