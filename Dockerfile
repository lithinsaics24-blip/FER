# Backend image for any container host (Hugging Face Spaces, Cloud Run, Fly.io, ...).
# Uses the TensorFlow-free server: models/numpy_weights.npz must be in the repo.
FROM python:3.11-slim

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements-server.txt .
RUN pip install --no-cache-dir -r requirements-server.txt

COPY --chown=user . .
RUN python download_models.py && chown -R user /app

USER user
ENV PORT=7860 FER_ENGINE=numpy
EXPOSE 7860
CMD gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120 app:app
