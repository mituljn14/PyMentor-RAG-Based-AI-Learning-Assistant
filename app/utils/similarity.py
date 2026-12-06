"""Vector normalization and batched cosine similarity utilities."""

from __future__ import annotations

import numpy as np

from app.core.exceptions import EmbeddingDimensionError, EmbeddingError


def normalize_vector(vector: np.ndarray | list[float]) -> np.ndarray:
    """L2-normalize a single 1D embedding vector safely."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise EmbeddingError("Embedding vector must be a non-empty 1D array.")
    if not np.all(np.isfinite(arr)):
        raise EmbeddingError("Embedding vector contains NaN or infinite values.")

    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def normalize_vectors(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize every row of a 2D embedding matrix safely."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise EmbeddingError("Embedding matrix must be a non-empty 2D array.")
    if not np.all(np.isfinite(arr)):
        raise EmbeddingError("Embedding matrix contains NaN or infinite values.")

    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    normalized = arr / safe_norms
    # Preserve zero rows as zero instead of dividing
    zero_mask = (norms == 0.0).flatten()
    if np.any(zero_mask):
        normalized[zero_mask] = 0.0
    return normalized


def cosine_similarity_batch(
    query_vector: np.ndarray | list[float],
    document_matrix: np.ndarray,
    *,
    matrix_is_normalized: bool = False,
) -> np.ndarray:
    """Compute cosine similarity between a query vector and a 2D matrix of embeddings."""
    query = normalize_vector(query_vector)
    matrix = document_matrix if matrix_is_normalized else normalize_vectors(document_matrix)

    if matrix.ndim != 2:
        raise EmbeddingError("Document embedding matrix must be 2-dimensional.")
    if query.shape[0] != matrix.shape[1]:
        raise EmbeddingDimensionError(
            f"Query embedding dimension ({query.shape[0]}) does not match "
            f"index dimension ({matrix.shape[1]}).",
            details={"query_dim": int(query.shape[0]), "index_dim": int(matrix.shape[1])},
        )

    scores = matrix @ query
    return np.clip(scores, -1.0, 1.0).astype(np.float32)
