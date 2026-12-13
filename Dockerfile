# Backend image for Hugging Face Spaces (Docker SDK) or any container host.
# Trained weights must be in models/ when the image is built (see README "Deployment").
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn

COPY --chown=user . .
RUN python download_models.py && chown -R user /app

USER user
ENV PORT=7860 TF_CPP_MIN_LOG_LEVEL=2
EXPOSE 7860
CMD gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 4 --timeout 120 app:app
