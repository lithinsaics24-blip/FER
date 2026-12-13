"""AffectLens - Hybrid Facial Emotion Recognition web application (Flask).

    python app.py            -> http://127.0.0.1:5000

Frames from the browser (webcam or uploaded image) are sent to /api/analyze,
processed in memory by the pipeline and discarded - nothing is stored on disk.
"""
from __future__ import annotations

import json
import os

from flask import Flask, jsonify, render_template, request, send_from_directory

import config
from fer.face_detection import decode_image
from fer.geometry import FEATURE_INFO
from fer.pipeline import EmotionPipeline

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024
pipeline = EmotionPipeline()

# CORS, so a frontend hosted elsewhere (e.g. GitHub Pages) can call the API.
# ALLOWED_ORIGINS: comma-separated origins, e.g. "https://user.github.io"; default "*".
ALLOWED_ORIGINS = [o.strip().rstrip("/") for o in os.environ.get("ALLOWED_ORIGINS", "*").split(",") if o.strip()]


@app.after_request
def add_cors_headers(resp):
    origin = request.headers.get("Origin", "")
    if "*" in ALLOWED_ORIGINS:
        resp.headers["Access-Control-Allow-Origin"] = "*"
    elif origin.rstrip("/") in ALLOWED_ORIGINS:
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Vary"] = "Origin"
    resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    resp.headers["Access-Control-Max-Age"] = "86400"
    return resp


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "Image too large (max 12 MB). Use a smaller photo."}), 413


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/status")
def status():
    s = pipeline.status()
    s["feature_info"] = {k: v[0] for k, v in FEATURE_INFO.items()}
    return jsonify(s)


@app.post("/api/analyze")
def analyze():
    payload = request.get_json(silent=True) or {}
    data = payload.get("image")
    if not data and "file" in request.files:
        data = request.files["file"].read()
    if not data:
        return jsonify({"error": "No image supplied."}), 400
    try:
        img = decode_image(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    if not pipeline.detector.available:
        return jsonify({"error": "No face detector available (OpenCV Haar cascade not found)."}), 500
    max_faces = 1 if payload.get("mode") == "live" and payload.get("single") else config.MAX_FACES
    return jsonify(pipeline.analyze(img, max_faces=max_faces))


@app.get("/api/metrics")
def metrics():
    if not config.METRICS_JSON.is_file():
        return jsonify({"error": "metrics.json not found - run python -m training.evaluate"}), 404
    return jsonify(json.loads(config.METRICS_JSON.read_text()))


@app.get("/figures/<path:name>")
def figures(name):
    return send_from_directory(config.MODELS_DIR / "figures", name)


if __name__ == "__main__":
    st = pipeline.status()
    print("Face detector :", st["detector"])
    print("Landmarks     :", "dlib 68-point" if st["landmarks_ready"] else "NOT FOUND (run download_models.py)")
    print("Models loaded :", st["models"], st["model_error"] or "")
    app.run(host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 5000)),
            debug=False, threaded=True)
