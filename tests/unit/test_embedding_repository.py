"""Unit tests for EmbeddingRepository persistence, compatibility, and validation."""

from __future__ import annotations

import joblib
import pandas as pd
import pytest

from app.core.exceptions import EmbeddingDimensionError, EmbeddingError
from app.repositories.embedding_repository import EmbeddingRepository


def test_embedding_repository_loads_legacy_schema_without_video_id(tmp_path):
    path = tmp_path / "legacy.joblib"
    df = pd.DataFrame(
        [
            {
                "number": "1",
                "title": "part1",
                "start": 0.0,
                "end": 5.0,
                "text": "Legacy chunk",
                "chunk_id": 0,
                "embedding": [1.0, 0.0, 0.0, 0.0],
            }
        ]
    )
    joblib.dump(df, path)

    repo = EmbeddingRepository(path, expected_dimension=4)
    assert repo.count() == 1
    assert repo.dimension() == 4


def test_embedding_repository_append_and_delete_by_video_id(tmp_path):
    path = tmp_path / "emb.joblib"
    repo = EmbeddingRepository(path, expected_dimension=4)
    ids = repo.append_chunks(
        [
            {"video_id": "v1", "number": "1", "title": "A", "start": 0.0, "end": 1.0, "text": "one", "embedding": [1, 0, 0, 0]},
            {"video_id": "v2", "number": "2", "title": "B", "start": 0.0, "end": 1.0, "text": "two", "embedding": [0, 1, 0, 0]},
        ]
    )
    assert ids == [0, 1]
    assert repo.count() == 2

    removed = repo.delete_by_video_id("v1")
    assert removed == 1
    assert repo.count() == 1


def test_embedding_repository_rejects_wrong_dimension(tmp_path):
    path = tmp_path / "emb.joblib"
    repo = EmbeddingRepository(path, expected_dimension=4)
    with pytest.raises(EmbeddingDimensionError):
        repo.append_chunks(
            [{"video_id": "v1", "number": "1", "title": "A", "start": 0.0, "end": 1.0, "text": "bad", "embedding": [1, 0]}]
        )


def test_embedding_repository_handles_corrupt_file(tmp_path):
    path = tmp_path / "corrupt.joblib"
    path.write_bytes(b"not-a-valid-joblib-pickle")
    repo = EmbeddingRepository(path, expected_dimension=4)
    with pytest.raises(EmbeddingError):
        repo.load()
