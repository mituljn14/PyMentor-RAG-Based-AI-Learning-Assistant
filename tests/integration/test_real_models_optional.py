"""Optional integration tests against live Ollama and existing embeddings.joblib.

Run explicitly when Ollama is running with bge-m3 and llama3.2 pulled:
    RUN_REAL_MODEL_TESTS=1 pytest tests/integration/test_real_models_optional.py
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from app.repositories.embedding_repository import EmbeddingRepository
from app.services.embedding_service import OllamaEmbeddingService
from app.services.rag_service import OllamaLLMProvider, RAGService
from app.services.retrieval_service import RetrievalService


@pytest.mark.skipif(
    not os.getenv("RUN_REAL_MODEL_TESTS"),
    reason="Set RUN_REAL_MODEL_TESTS=1 to run live Ollama + embeddings.joblib integration tests.",
)
def test_real_ollama_rag_pipeline():
    embeddings_path = Path("data/embeddings/embeddings.joblib")
    if not embeddings_path.exists():
        embeddings_path = Path("embeddings.joblib")
    assert embeddings_path.exists(), "embeddings.joblib must exist for live integration test."

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    embedder = OllamaEmbeddingService(base_url=base_url, model=os.getenv("EMBEDDING_MODEL", "bge-m3"))
    assert embedder.is_healthy(), f"Ollama not reachable at {base_url}"

    repo = EmbeddingRepository(embeddings_path, expected_dimension=1024)
    retrieval = RetrievalService(embedder, repo, default_top_k=5, default_similarity_threshold=0.30)
    llm = OllamaLLMProvider(base_url=base_url, model=os.getenv("LLM_MODEL", "llama3.2"))
    rag = RAGService(retrieval, llm)

    result = rag.answer_question("What is a Python list?", persist_history=False)
    assert result.grounded is True
    assert len(result.sources) > 0
    assert len(result.answer) > 20
