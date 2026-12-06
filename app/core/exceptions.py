"""Domain exception hierarchy and Flask HTTP error handlers."""

from __future__ import annotations

import logging
from typing import Any

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

logger = logging.getLogger(__name__)


class PyMentorError(Exception):
    """Base exception for all PyMentor application errors."""

    status_code: int = 500
    error_code: str = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code
        self.details = details or {}


class ValidationError(PyMentorError):
    """Raised when user input or uploaded media fails validation."""

    status_code = 400
    error_code = "validation_error"


class NotFoundError(PyMentorError):
    """Raised when a requested resource does not exist."""

    status_code = 404
    error_code = "not_found"


class ConflictError(PyMentorError):
    """Raised when an operation conflicts with existing state."""

    status_code = 409
    error_code = "conflict"


class VideoProcessingError(PyMentorError):
    """Raised when FFmpeg or video processing fails."""

    status_code = 422
    error_code = "video_processing_error"


class FFmpegNotFoundError(VideoProcessingError):
    """Raised when the FFmpeg executable is not installed or accessible."""

    status_code = 503
    error_code = "ffmpeg_unavailable"


class TranscriptionError(PyMentorError):
    """Raised when speech-to-text transcription fails."""

    status_code = 500
    error_code = "transcription_error"


class EmbeddingError(PyMentorError):
    """Raised when embedding generation or loading fails."""

    status_code = 502
    error_code = "embedding_error"


class EmbeddingDimensionError(EmbeddingError):
    """Raised when embedding dimensions do not match the configured index."""

    status_code = 422
    error_code = "embedding_dimension_mismatch"


class ExternalServiceError(PyMentorError):
    """Raised when an external service (e.g., Ollama) is unreachable or fails."""

    status_code = 503
    error_code = "external_service_unavailable"


class StorageError(PyMentorError):
    """Raised when file or artifact persistence fails."""

    status_code = 500
    error_code = "storage_error"


def register_error_handlers(app: Flask) -> None:
    """Register consistent JSON error handlers on the Flask app."""

    @app.errorhandler(PyMentorError)
    def handle_pymentor_error(exc: PyMentorError):
        logger.warning(
            "Handled application error [%s]: %s",
            exc.error_code,
            exc.message,
            extra={"status_code": exc.status_code, "path": request.path},
        )
        payload: dict[str, Any] = {
            "error": {
                "code": exc.error_code,
                "message": exc.message,
            }
        }
        if exc.details:
            payload["error"]["details"] = exc.details
        return jsonify(payload), exc.status_code

    @app.errorhandler(RequestEntityTooLarge)
    def handle_file_too_large(_exc: RequestEntityTooLarge):
        max_mb = app.config.get("MAX_UPLOAD_SIZE_MB", 500)
        return (
            jsonify(
                {
                    "error": {
                        "code": "file_too_large",
                        "message": f"Uploaded file exceeds the maximum allowed size of {max_mb} MB.",
                    }
                }
            ),
            413,
        )

    @app.errorhandler(HTTPException)
    def handle_http_exception(exc: HTTPException):
        return (
            jsonify(
                {
                    "error": {
                        "code": exc.name.lower().replace(" ", "_"),
                        "message": exc.description,
                    }
                }
            ),
            exc.code or 500,
        )

    @app.errorhandler(Exception)
    def handle_unexpected_exception(exc: Exception):
        logger.exception("Unhandled exception at %s %s", request.method, request.path)
        return (
            jsonify(
                {
                    "error": {
                        "code": "internal_server_error",
                        "message": "An unexpected internal error occurred.",
                    }
                }
            ),
            500,
        )
