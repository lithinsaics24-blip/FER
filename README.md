# AffectLens – Hybrid Facial Emotion Recognition

**Facial Emotion Recognition using Geometric Landmark Features**
B.M.S. College of Engineering · Department of CSE
Amasa Lithin Sai Reddy (1BF24CS039) · Amit J (1BF24CS041) · Guide: Dr. G R Asha

A web application that recognises seven emotions (Angry, Disgust, Fear, Happy, Sad, Surprise, Neutral)
from images and live webcam video. It combines a lightweight **CNN** (appearance) with **geometric
features** (distances and angles between 68 dlib landmarks) through a **quality-aware attention gate**.

```
Image / webcam ─► Face detection (Haar + HOG fallback, CLAHE)
                      ├─► Roll-aligned 48×48 face ─► Lightweight CNN ──────────────┐
                      └─► 68 dlib landmarks ─► 34 distances/angles + 136 coords ──►├─► Quality-aware fusion ─► 7 emotions
                                     └─► landmark quality q ───────────────────────┘
```

## Project layout

| Path | Purpose |
|---|---|
| `fer/face_detection.py` | **Module 1** – image decoding, CLAHE, Haar cascade + dlib HOG fallback |
| `fer/landmarks.py` | **Module 2** – dlib 68-point landmarks, head pose, landmark-quality score |
| `fer/geometry.py` | **Module 3** – pose normalisation, distances, angles, feature vector (170-d) |
| `fer/models.py` | **Module 4 + fusion** – CNN-only, geometric-only and fused networks |
| `fer/preprocess.py` | shared face alignment / cropping (identical for training and inference) |
| `fer/pipeline.py` | end-to-end inference used by the web app |
| `training/` | FER2013 loading, feature pre-computation, training, evaluation |
| `app.py`, `templates/`, `static/` | Flask web application |
| `tests/` | unit tests (geometry) and a model smoke test |

## 1. Install (Python 3.10 – 3.12)

```bash
python -m venv venv
venv\Scripts\activate            # Windows      (Linux/macOS: source venv/bin/activate)
pip install -r requirements.txt
python download_models.py        # dlib 68-point landmark model -> models/ (~100 MB)
python tests/smoke_test_models.py   # checks TensorFlow + the three networks
```
If `dlib-bin` fails to install, use `pip install dlib` (needs CMake and a C++ compiler), or on
conda: `conda install -c conda-forge dlib`.

## 2. Get FER2013

Download from Kaggle (either version works):
* `fer2013.csv` (columns `emotion, pixels, Usage`) – Training / PublicTest (validation) / PrivateTest (test), or
* the image-folder version `train/<emotion>/*.png`, `test/<emotion>/*.png` (10 % of train becomes validation).

Put it in `data/` (e.g. `data/fer2013.csv` or `data/fer2013/`).

## 3. Train and evaluate

```bash
python -m training.prepare_features --data data/fer2013.csv   # landmarks + geometry, ~5-15 min
python -m training.train                                      # CNN-only, geometric-only, fused
python -m training.evaluate --data data/fer2013.csv           # metrics.json + figures
```
Training on a laptop CPU takes roughly 1–3 hours in total (much faster on a GPU or Google Colab –
upload the project folder and run the same commands). Use `--epochs-cnn 30` etc. for a quicker run.

Outputs in `models/`: `cnn_only.weights.h5`, `geometric_only.weights.h5`, `fused.weights.h5`,
`geo_scaler.npz`, `metrics.json`, `training_history.json` and `figures/*.png`
(confusion matrices and per-class F1, ready for the report).

## 4. Run the web application

```bash
python app.py        # open http://127.0.0.1:5000
```

| Page | What it does |
|---|---|
| Live analysis | Webcam → per-frame emotion, landmark mesh, CNN vs geometry vs fused comparison, landmark quality, geometry weight, head pose, geometric features, per-module latency, FPS, temporal smoothing |
| Image analysis | Upload / drag-and-drop, up to 5 faces, annotated download |
| Session insights | Emotion timeline, distribution, valence trend, CSV export |
| Model evaluation | Accuracy, precision, recall, F1, confusion matrices, occlusion robustness (reads `models/metrics.json`) |
| How it works | Architecture, modules, research gaps addressed, team |

The app degrades gracefully: without trained weights it still detects faces, landmarks and geometric
features; without the dlib model it predicts with the CNN alone (geometric branch gated off).
The webcam works on `localhost`; to use it from another device serve the app over HTTPS.

## 5. Deployment (GitHub Pages frontend + Render backend)

GitHub Pages only serves static files, so the site is split in two:

| Part | Where | What |
|---|---|---|
| Frontend | GitHub Pages | `templates/` + `static/`, built by `.github/workflows/pages.yml` |
| Backend | Render (free plan) | `app.py` + the pipeline, configured by `render.yaml` |

The server does **not** need TensorFlow. Training exports the networks to `models/numpy_weights.npz`
and `fer/npmodels.py` runs them with NumPy (same outputs as Keras to ~1e-7). The server
uses about 250 MB of RAM, which fits Render's free 512 MB instance. Server packages are in `requirements-server.txt`.

### Step 1 – put the trained model files in the repository
After training (section 3) `models/` holds `numpy_weights.npz`, `geo_scaler.npz`, `metrics.json` and `figures/`.
If you trained before this export existed, run `python -m training.export_numpy` once. Then:
```bash
git add models/numpy_weights.npz models/geo_scaler.npz models/metrics.json models/figures
git commit -m "Add trained models"
git push
```
The dlib landmark model is not committed (100 MB); Render downloads it during the build.

### Step 2 – backend on Render
1. Sign in at render.com with GitHub and allow access to this repository.
2. **New → Blueprint**, pick this repository, and click **Apply**. `render.yaml` sets up everything
   (Python 3.11, build command, gunicorn start command, health check, CORS for the GitHub Pages site).
3. Wait for the first build (~5 min). The backend URL looks like `https://affectlens-api-khi0.onrender.com` (this project's service).
   Open `<url>/api/status`: `"engine": "numpy"` and all `models` `true` means it is ready.

Free Render services sleep after 15 minutes without traffic; the first request after that takes about a minute.
If the Pages site is at another address, change `ALLOWED_ORIGINS` in the Render dashboard (Environment).

### Step 3 – frontend on GitHub Pages
1. Repository **Settings → Pages → Source: GitHub Actions**.
2. **Settings → Secrets and variables → Actions → Variables**: add `BACKEND_URL` = the Render URL.
3. **Actions → Deploy frontend to GitHub Pages → Run workflow**.
4. The site is at `https://<github-user>.github.io/<repo>/`. Any backend can be tried with
   `?api=https://other-backend` (remembered in the browser; `?api=` resets it).

The webcam works because both sites use HTTPS. The same backend also runs in Docker (`Dockerfile`,
port 7860), for example on Hugging Face Spaces, Google Cloud Run or Fly.io.

## Research gaps addressed

| Gap (literature survey) | Response in this system |
|---|---|
| Landmark-only methods miss appearance cues; sadness and fear stay low [2] | CNN + geometry fusion; class-balanced loss weights and label smoothing; per-class F1 reported |
| Occluded faces remain difficult [3] | Random-erasing augmentation, modality dropout, quality-aware gate; occlusion test (eyes, mouth, random patch) with landmarks re-detected |
| Pixel-only CNN uses no explicit geometry, 63 % on FER-2013 [5] | Dedicated geometric branch (34 hand-crafted + 136 coordinates); side-by-side branch comparison |
| Deep hybrid needs a heavy alignment network and backbone [4] | ~1.24 M-parameter CNN + dlib regression-tree landmarks, CPU only, latency measured |
| Offline benchmarks, no live-camera test [3], [4] | Live webcam mode with FPS, per-module latency and temporal smoothing |
| Frontal, controlled data; dependence on landmark accuracy [2] | Roll alignment, invariant features, CLAHE, HOG fallback, head pose and landmark-quality score |

## Tests

```bash
python tests/test_geometry.py         # geometric features: invariance, distances, angles, pose, quality
python tests/smoke_test_models.py     # networks build, train one step, save/load weights
```

## Privacy

Frames are processed in memory and discarded; nothing is written to disk. This is a research
prototype and not a medical or diagnostic tool.
