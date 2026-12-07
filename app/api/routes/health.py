"""Health and readiness check endpoints."""

from __future__ import annotations

import shutil

from flask import Blueprint, jsonify
from sqlalchemy.exc import SQLAlchemyError

from app.api.dependencies import get_container
from app.models.schemas import HealthResponse

health_bp = Blueprint("health", __name__)


@health_bp.get("/health")
def health_check():
    """Liveness probe returning 200 if the Flask process is responsive."""
    container = get_container()
    payload = HealthResponse(
        status="ok",
        app=container.settings.app_name,
        environment=container.settings.app_env,
        checks={"process": "alive"},
    )
    return jsonify(payload.model_dump()), 200


@health_bp.get("/ready")
def readiness_check():
    """Readiness probe checking database, vector index, FFmpeg, and Ollama."""
    container = get_container()
    db_ok = False
    try:
        db_ok = container.video_repo.ping()
    except SQLAlchemyError:
        db_ok = False

    ollama_ok = False
    if hasattr(container.embedding_service, "is_healthy"):
        ollama_ok = bool(container.embedding_service.is_healthy())

    ffmpeg_ok = shutil.which(container.settings.ffmpeg_binary) is not None
    chunks_count = container.embedding_repo.count()

    checks = {
        "database": "ok" if db_ok else "error",
        "embeddings_indexed": chunks_count,
        "embedding_dimension": container.embedding_repo.dimension(),
        "ffmpeg": "available" if ffmpeg_ok else "missing",
        "ollama": "reachable" if ollama_ok else "unreachable",
    }
    status_code = 200 if db_ok else 503
    payload = HealthResponse(
        status="ready" if db_ok else "degraded",
        app=container.settings.app_name,
        environment=container.settings.app_env,
        checks=checks,
    )
    return jsonify(payload.model_dump()), status_code
