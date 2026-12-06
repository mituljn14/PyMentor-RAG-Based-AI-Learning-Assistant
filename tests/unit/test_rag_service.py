"""Unit tests for RAGService orchestration and failure handling."""

from __future__ import annotations

import pytest

from app.core.exceptions import ExternalServiceError, ValidationError
from app.services.rag_service import LLMProvider, RAGService
from tests.fakes import FakeLLMProvider


class FailingLLMProvider(LLMProvider):
    def generate(self, prompt: str) -> str:
        raise ExternalServiceError("Ollama unavailable")


def test_rag_service_rejects_short_question(fake_container):
    with pytest.raises(ValidationError):
        fake_container.rag_service.answer_question(" ")


def test_rag_service_mode_resolution():
    assert RAGService.resolve_mode("Explain lists")[0] == "Detailed"
    assert RAGService.resolve_mode("What is a list?")[0] == "Concise"
    assert RAGService.resolve_mode("What is a list?", "detailed")[0] == "Detailed"


def test_rag_service_returns_grounded_answer_and_saves_history(fake_container):
    result = fake_container.rag_service.answer_question("Explain Python list")
    assert result.grounded is True
    assert result.mode == "Detailed"
    assert len(result.sources) >= 1
    assert result.sources[0].title == "Python Lists"
    assert isinstance(fake_container.llm_provider, FakeLLMProvider)
    assert "Python lists are ordered mutable collections" in fake_container.llm_provider.last_prompt

    history = fake_container.video_repo.list_history()
    assert len(history) == 1
    assert history[0].question == "Explain Python list"


def test_rag_service_does_not_fabricate_when_no_context_matches(fake_container):
    result = fake_container.rag_service.answer_question("Tell me about quantum unrelated topics")
    assert result.grounded is False
    assert result.sources == []
    assert "could not find relevant content" in result.answer.lower()


def test_rag_service_propagates_llm_failure(fake_container):
    failing_rag = RAGService(
        retrieval_service=fake_container.retrieval_service,
        llm_provider=FailingLLMProvider(),
        video_repository=fake_container.video_repo,
    )
    with pytest.raises(ExternalServiceError):
        failing_rag.answer_question("What is a Python list?")
