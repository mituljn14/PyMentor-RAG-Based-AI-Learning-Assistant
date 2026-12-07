"""Deterministic fake ML providers for unit and integration tests."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from app.services.embedding_service import EmbeddingProvider
from app.services.rag_service import LLMProvider
from app.utils.similarity import normalize_vector


class FakeEmbeddingProvider(EmbeddingProvider):
    """Deterministic lightweight embedding provider for tests (dim=8)."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = np.zeros(self.dim, dtype=np.float32)
            lower = text.lower()
            if "list" in lower:
                vec[0] = 1.0
            elif "loop" in lower or "for" in lower:
                vec[1] = 1.0
            elif "exception" in lower or "error" in lower:
                vec[2] = 1.0
            elif "unrelated" in lower or "quantum" in lower:
                vec[7] = 1.0
            else:
                vec[3] = 1.0
            vectors.append(normalize_vector(vec).tolist())
        return vectors


class FakeLLMProvider(LLMProvider):
    """Deterministic fake LLM provider that echoes prompt grounding info."""

    def __init__(self, response_text: str = "Grounded answer citing Video #1 (0.0s - 15.0s).") -> None:
        self.response_text = response_text
        self.last_prompt: str | None = None

    def generate(self, prompt: str) -> str:
        self.last_prompt = prompt
        return self.response_text
