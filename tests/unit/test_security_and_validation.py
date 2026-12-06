"""Unit tests for upload validation and path traversal protection."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from werkzeug.datastructures import FileStorage

from app.core.exceptions import ValidationError
from app.core.security import safe_resolve_path, sanitize_filename, validate_video_upload


def test_sanitize_filename_strips_paths():
    assert sanitize_filename("../../etc/passwd.mp4") == "etc_passwd.mp4"


def test_sanitize_filename_rejects_empty():
    with pytest.raises(ValidationError):
        sanitize_filename("   ")


def test_safe_resolve_path_blocks_traversal(tmp_path: Path):
    with pytest.raises(ValidationError):
        safe_resolve_path(tmp_path, "../outside.txt")


def test_safe_resolve_path_allows_nested(tmp_path: Path):
    resolved = safe_resolve_path(tmp_path, "uploads/video1.mp4")
    assert resolved == (tmp_path / "uploads" / "video1.mp4").resolve()


def test_validate_video_upload_accepts_valid_mp4():
    stream = io.BytesIO(b"0" * 1024)
    fs = FileStorage(stream=stream, filename="lecture 1.mp4", content_type="video/mp4")
    name, ext, size = validate_video_upload(
        fs, allowed_extensions={".mp4", ".mkv"}, max_size_bytes=10_000
    )
    assert name == "lecture_1.mp4"
    assert ext == ".mp4"
    assert size == 1024


def test_validate_video_upload_rejects_bad_extension():
    stream = io.BytesIO(b"hello")
    fs = FileStorage(stream=stream, filename="script.exe", content_type="application/octet-stream")
    with pytest.raises(ValidationError):
        validate_video_upload(fs, allowed_extensions={".mp4"}, max_size_bytes=10_000)


def test_validate_video_upload_rejects_empty_file():
    stream = io.BytesIO(b"")
    fs = FileStorage(stream=stream, filename="empty.mp4", content_type="video/mp4")
    with pytest.raises(ValidationError):
        validate_video_upload(fs, allowed_extensions={".mp4"}, max_size_bytes=10_000)


def test_validate_video_upload_rejects_oversized_file():
    stream = io.BytesIO(b"0" * 2048)
    fs = FileStorage(stream=stream, filename="huge.mp4", content_type="video/mp4")
    with pytest.raises(ValidationError):
        validate_video_upload(fs, allowed_extensions={".mp4"}, max_size_bytes=1024)
