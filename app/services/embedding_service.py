"""Reusable embedding interfaces and Ollama BGE-M3 embedding client."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np
import requests

from app.core.exceptions import EmbeddingDimensionError, EmbeddingError, ExternalServiceError
from app.utils.similarity import normalize_vector

logger = logging.getLogger(__name__)


class EmbeddingProvider(ABC):
    """Abstract interface for text embedding providers."""

    @abstractmethod
    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate normalized embedding vectors for a sequence of texts."""

    def embed_query(self, text: str) -> list[float]:
        """Generate a normalized embedding vector for a single query string."""
        vectors = self.embed_texts([text])
        if not vectors:
            raise EmbeddingError("Embedding provider returned no vector for query.")
        return vectors[0]


class OllamaEmbeddingService(EmbeddingProvider):
    """Ollama `/api/embed` client configured for BGE-M3 with batching and normalization."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "bge-m3",
        expected_dimension: int = 1024,
        batch_size: int = 32,
        timeout_seconds: int = 120,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.expected_dimension = expected_dimension
        self.batch_size = max(1, batch_size)
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned = [str(t).strip() for t in texts if str(t).strip()]
        if not cleaned:
            return []

        all_vectors: list[list[float]] = []
        for start in range(0, len(cleaned), self.batch_size):
            batch = cleaned[start : start + self.batch_size]
            batch_vectors = self._request_embed_batch(batch)
            all_vectors.extend(batch_vectors)
        return all_vectors

    def _request_embed_batch(self, batch: list[str]) -> list[list[float]]:
        url = f"{self.base_url}/api/embed"
        try:
            response = self._session.post(
                url,
                json={"model": self.model, "input": batch},
                timeout=self.timeout_seconds,
            )
        except requests.RequestException as exc:
            raise ExternalServiceError(
                f"Unable to reach Ollama embedding endpoint at {url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise ExternalServiceError(
                f"Ollama embedding request failed with HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise EmbeddingError("Invalid JSON received from Ollama embedding endpoint.") from exc

        raw_embeddings = payload.get("embeddings")
        if not isinstance(raw_embeddings, list) or len(raw_embeddings) != len(batch):
            raise EmbeddingError(
                f"Ollama returned unexpected embeddings payload (expected {len(batch)} vectors)."
            )

        normalized_vectors: list[list[float]] = []
        for vec in raw_embeddings:
            arr = np.asarray(vec, dtype=np.float32)
            if self.expected_dimension and arr.shape != (self.expected_dimension,):
                raise EmbeddingDimensionError(
                    f"Model '{self.model}' returned dimension {arr.shape}, "
                    f"expected ({self.expected_dimension},)."
                )
            normalized_vectors.append(normalize_vector(arr).tolist())

        return normalized_vectors

    def is_healthy(self) -> bool:
        """Check whether the Ollama server responds on /api/tags."""
        try:
            resp = self._session.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False
