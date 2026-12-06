"""Unit tests for vector normalization, cosine similarity, and retrieval."""

from __future__ import annotations

import numpy as np
import pytest

from app.core.exceptions import EmbeddingDimensionError
from app.repositories.embedding_repository import EmbeddingRepository
from app.services.retrieval_service import RetrievalService
from app.utils.similarity import cosine_similarity_batch, normalize_vector, normalize_vectors
from tests.fakes import FakeEmbeddingProvider


def test_normalize_handles_zero_vector():
    zero = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    out = normalize_vector(zero)
    assert np.allclose(out, zero)


def test_cosine_similarity_batch_accuracy():
    matrix = normalize_vectors(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32))
    scores = cosine_similarity_batch([1.0, 0.0], matrix, matrix_is_normalized=True)
    assert pytest.approx(scores[0], abs=1e-5) == 1.0
    assert pytest.approx(scores[1], abs=1e-5) == 0.0
    assert pytest.approx(scores[2], abs=1e-5) == 0.7071067


def test_cosine_similarity_dimension_mismatch_raises():
    matrix = np.ones((2, 4), dtype=np.float32)
    with pytest.raises(EmbeddingDimensionError):
        cosine_similarity_batch([1.0, 0.0], matrix)


def test_retrieval_respects_top_k_and_threshold(tmp_path):
    repo = EmbeddingRepository(tmp_path / "emb.joblib", expected_dimension=8)
    embedder = FakeEmbeddingProvider(dim=8)
    texts = [
        "Python list slicing and indexing",
        "Python list comprehension basics",
        "For loop iteration in Python",
    ]
    vecs = embedder.embed_texts(texts)
    repo.append_chunks(
        [
            {"video_id": "v1", "number": "1", "title": "Lists", "start": 0.0, "end": 5.0, "text": texts[0], "embedding": vecs[0]},
            {"video_id": "v1", "number": "1", "title": "Lists", "start": 5.0, "end": 10.0, "text": texts[1], "embedding": vecs[1]},
            {"video_id": "v2", "number": "2", "title": "Loops", "start": 0.0, "end": 5.0, "text": texts[2], "embedding": vecs[2]},
        ]
    )

    service = RetrievalService(
        embedding_provider=embedder,
        embedding_repository=repo,
        default_top_k=2,
        default_similarity_threshold=0.5,
    )
    hits = service.retrieve("What is a Python list?")
    assert len(hits) == 2
    assert all(h.similarity_score >= 0.5 for h in hits)
    assert all("list" in h.text.lower() for h in hits)

    empty_hits = service.retrieve("Tell me about quantum computing")
    assert empty_hits == []
