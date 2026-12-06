# ==============================================================================
# PyMentor Production Dockerfile
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_ENV=production \
    HOST=0.0.0.0 \
    PORT=5000 \
    WHISPER_CACHE_DIR=/app/storage/whisper_cache \
    XDG_CACHE_HOME=/app/storage/cache

WORKDIR /app

# Install system runtime dependencies (FFmpeg for video/audio extraction)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN groupadd --gid 10001 pymentor \
    && useradd --uid 10001 --gid 10001 --create-home --shell /bin/bash pymentor

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

# Install Python dependencies first for layer caching (CPU torch wheel by default;
# override TORCH_INDEX_URL with CUDA wheel URL on GPU hosts)
COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install --no-cache-dir torch --index-url ${TORCH_INDEX_URL} \
    && pip install -r requirements.txt

# Copy application source and scripts
COPY pyproject.toml ./
COPY app ./app
COPY scripts ./scripts

# Prepare persistent mount points owned by non-root user
RUN mkdir -p /app/data/uploads /app/data/transcripts /app/data/processed /app/data/embeddings /app/storage/whisper_cache /app/storage/cache \
    && chown -R pymentor:pymentor /app

USER pymentor

EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD ["python", "scripts/health_check.py"]

# Single worker + gthread keeps background pipeline state and normalized vector cache
# in one process without duplicating large embedding/Whisper memory across forks.
CMD ["gunicorn", "--workers", "1", "--threads", "4", "--worker-class", "gthread", "--bind", "0.0.0.0:5000", "--timeout", "300", "--graceful-timeout", "30", "--access-logfile", "-", "--error-logfile", "-", "app.main:app"]
