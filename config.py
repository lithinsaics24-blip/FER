"""Central configuration for the Hybrid Facial Emotion Recognition system."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"

# Seven FER2013 emotion classes, in FER2013 label order (0..6)
EMOTIONS = ["Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"]
NUM_CLASSES = len(EMOTIONS)

# Valence of each emotion (used by the session-insights page)
VALENCE = {"Angry": -0.8, "Disgust": -0.7, "Fear": -0.6, "Happy": 0.9,
           "Sad": -0.7, "Surprise": 0.3, "Neutral": 0.0}

IMG_SIZE = 48                      # CNN input size (FER2013 native resolution)
LANDMARK_UPSCALE = 192             # FER crops are upscaled before running dlib

# Model artefacts (written by training/train.py)
DLIB_PREDICTOR = MODELS_DIR / "shape_predictor_68_face_landmarks.dat"
# OpenCV YuNet face detector (MIT licence, opencv_zoo), used to reject Haar false positives
YUNET_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
CNN_WEIGHTS = MODELS_DIR / "cnn_only.weights.h5"
GEO_WEIGHTS = MODELS_DIR / "geometric_only.weights.h5"
FUSED_WEIGHTS = MODELS_DIR / "fused.weights.h5"
GEO_SCALER = MODELS_DIR / "geo_scaler.npz"
NUMPY_WEIGHTS = MODELS_DIR / "numpy_weights.npz"   # TensorFlow-free copy (training/export_numpy.py)
METRICS_JSON = MODELS_DIR / "metrics.json"
FEATURES_NPZ = DATA_DIR / "fer_features.npz"

# Inference behaviour
MAX_FACES = 5
MIN_FACE_PX = 40
