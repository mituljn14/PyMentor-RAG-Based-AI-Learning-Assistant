"""Security helpers: upload validation, path traversal protection, and CORS."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

from flask import Flask
from flask_cors import CORS
from werkzeug.datastructures import FileStorage
from werkzeug.utils import secure_filename

from app.core.config import Settings
from app.core.exceptions import ValidationError

ALLOWED_VIDEO_MIME_PREFIXES = ("video/", "application/octet-stream")


def sanitize_filename(filename: str) -> str:
    """Sanitize a user-supplied filename and reject empty results."""
    cleaned = secure_filename(filename or "")
    if not cleaned:
        raise ValidationError("Invalid or empty filename.")
    return cleaned


def safe_resolve_path(base_dir: Path, relative_path: str | Path) -> Path:
    """Resolve a path inside base_dir, raising ValidationError on traversal attempts."""
    base_resolved = Path(base_dir).resolve()
    target = (base_resolved / relative_path).resolve()
    try:
        target.relative_to(base_resolved)
    except ValueError as exc:
        raise ValidationError("Invalid file path: directory traversal is not permitted.") from exc
    return target


def validate_video_upload(
    file_storage: FileStorage | None,
    *,
    allowed_extensions: Iterable[str],
    max_size_bytes: int,
) -> tuple[str, str, int]:
    """Validate uploaded video file extension, MIME type, and size.

    Returns:
        Tuple of (sanitized_filename, extension, file_size_bytes).
    """
    if file_storage is None or not file_storage.filename:
        raise ValidationError("No video file provided.")

    sanitized = sanitize_filename(file_storage.filename)
    ext = Path(sanitized).suffix.lower()
    allowed_set = {e.lower() for e in allowed_extensions}
    if ext not in allowed_set:
        raise ValidationError(
            f"Unsupported video extension '{ext}'. Allowed: {', '.join(sorted(allowed_set))}."
        )

    mimetype = (file_storage.mimetype or "").lower().strip()
    if mimetype and not any(mimetype.startswith(prefix) for prefix in ALLOWED_VIDEO_MIME_PREFIXES):
        raise ValidationError(f"Unsupported content type '{mimetype}'.")

    # Determine stream size without loading the entire video into memory
    stream = file_storage.stream
    current_pos = stream.tell()
    stream.seek(0, os.SEEK_END)
    size_bytes = stream.tell()
    stream.seek(current_pos, os.SEEK_SET)

    if size_bytes <= 0:
        raise ValidationError("Uploaded video file is empty.")
    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes // (1024 * 1024)
        raise ValidationError(f"Video exceeds maximum upload size of {max_mb} MB.")

    return sanitized, ext, size_bytes


def configure_security(app: Flask, settings: Settings) -> None:
    """Apply Flask security settings, optional CORS, and HTTP security headers."""
    app.config["SECRET_KEY"] = settings.secret_key
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_size_bytes
    app.config["MAX_UPLOAD_SIZE_MB"] = settings.max_upload_size_mb

    if settings.cors_origins_list:
        CORS(app, resources={r"/api/*": {"origins": settings.cors_origins_list}})

    @app.after_request
    def add_security_headers(response):
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        return response
