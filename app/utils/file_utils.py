"""Streaming file I/O and cryptographic hashing utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import BinaryIO

CHUNK_SIZE = 1024 * 1024  # 1 MiB streaming buffer


def ensure_dir(path: Path) -> Path:
    """Ensure a directory exists and return it."""
    path.mkdir(parents=True, exist_ok=True)
    return path


def stream_save_file(stream: BinaryIO, destination: Path) -> tuple[int, str]:
    """Stream an input file object to disk while computing SHA-256 and byte count."""
    ensure_dir(destination.parent)
    digest = hashlib.sha256()
    total_bytes = 0

    stream.seek(0)
    with open(destination, "wb") as out_file:
        while True:
            chunk = stream.read(CHUNK_SIZE)
            if not chunk:
                break
            out_file.write(chunk)
            digest.update(chunk)
            total_bytes += len(chunk)

    return total_bytes, digest.hexdigest()


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of an existing file without loading it all into RAM."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()
