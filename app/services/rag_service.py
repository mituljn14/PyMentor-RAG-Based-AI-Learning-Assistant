"""Retrieval-Augmented Generation (RAG) orchestration and Ollama LLM service."""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import requests

from app.core.exceptions import ExternalServiceError, ValidationError
from app.models.schemas import QuestionResponse, RetrievedChunk
from app.repositories.video_repository import VideoRepository
from app.services.retrieval_service import RetrievalService

logger = logging.getLogger(__name__)

DETAILED_PREFIXES = ("explain", "describe", "how", "in detail", "why", "compare")


class LLMProvider(ABC):
    """Abstract interface for text generation providers."""

    @abstractmethod
    def generate(self, prompt: str) -> str:
        """Generate an answer from a constructed prompt."""


class OllamaLLMProvider(LLMProvider):
    """Ollama `/api/generate` client configured for Llama 3.2."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434",
        model: str = "llama3.2",
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout_seconds: int = 120,
        session: requests.Session | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()

    def generate(self, prompt: str) -> str:
        url = f"{self.base_url}/api/generate"
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }
        try:
            response = self._session.post(url, json=payload, timeout=self.timeout_seconds)
        except requests.RequestException as exc:
            raise ExternalServiceError(
                f"Unable to reach Ollama generation endpoint at {url}: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise ExternalServiceError(
                f"Ollama generation failed with HTTP {response.status_code}: {response.text[:300]}"
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise ExternalServiceError("Invalid JSON received from Ollama generation endpoint.") from exc

        text = data.get("response")
        if not isinstance(text, str) or not text.strip():
            raise ExternalServiceError("Ollama returned an empty response.")
        return text.strip()


class RAGService:
    """Orchestrates question validation, retrieval, prompt construction, and LLM generation."""

    def __init__(
        self,
        retrieval_service: RetrievalService,
        llm_provider: LLMProvider,
        video_repository: VideoRepository | None = None,
    ) -> None:
        self.retrieval_service = retrieval_service
        self.llm_provider = llm_provider
        self.video_repository = video_repository

    @staticmethod
    def resolve_mode(question: str, requested_mode: str | None = None) -> tuple[str, str]:
        """Resolve answer verbosity mode ('Detailed' or 'Concise')."""
        if requested_mode == "detailed":
            return "Detailed", "FULL detailed explanation"
        if requested_mode == "concise":
            return "Concise", "SHORT precise answer"

        long_mode = question.lower().strip().startswith(DETAILED_PREFIXES)
        if long_mode:
            return "Detailed", "FULL detailed explanation"
        return "Concise", "SHORT precise answer"

    @staticmethod
    def build_prompt(question: str, chunks: list[RetrievedChunk], mode_text: str) -> str:
        """Construct a strictly grounded prompt with retrieved video chunks."""
        context_records = [
            {
                "video_number": chunk.number,
                "title": chunk.title,
                "start_seconds": chunk.start,
                "end_seconds": chunk.end,
                "similarity": chunk.similarity_score,
                "text": chunk.text,
            }
            for chunk in chunks
        ]
        context_json = json.dumps(context_records, ensure_ascii=False, indent=2)

        return (
            "You are PyMentor, an intelligent domain-independent AI tutor.\n\n"
            f"RETRIEVED VIDEO CONTEXT:\n{context_json}\n\n"
            f'USER QUESTION:\n"{question}"\n\n'
            f"TASK MODE:\n{mode_text}\n\n"
            "STRICT RULES:\n"
            "- Answer ONLY using the RETRIEVED VIDEO CONTEXT above. Do NOT use outside knowledge or fabricate facts.\n"
            "- If the context does not contain enough information to answer the question, explicitly say so.\n"
            "- If FULL detailed explanation mode: explain thoroughly with concepts and examples grounded in the context.\n"
            "- If SHORT precise answer mode: keep the explanation concise (2-4 sentences).\n"
            "- Reference the relevant video number, title, and exact timestamps (start_seconds to end_seconds) where the topic is covered.\n"
        )

    def answer_question(
        self,
        question: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        mode: str | None = None,
        persist_history: bool = True,
    ) -> QuestionResponse:
        """Run the full RAG pipeline and return an answer with retrieved source chunks."""
        cleaned = (question or "").strip()
        if len(cleaned) < 2:
            raise ValidationError("Question must be at least 2 characters long.")

        started = time.perf_counter()
        mode_label, mode_text = self.resolve_mode(cleaned, mode)

        chunks = self.retrieval_service.retrieve(
            cleaned,
            top_k=top_k,
            similarity_threshold=similarity_threshold,
        )

        if not chunks:
            elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
            fallback = (
                "I could not find relevant content in the indexed videos to answer that question "
                "with sufficient confidence. Try rephrasing your question or uploading a video "
                "that covers this topic."
            )
            if persist_history and self.video_repository is not None:
                self.video_repository.add_history(cleaned, fallback, mode_label)

            logger.info(
                "No context met similarity threshold; returned grounded fallback.",
                extra={"latency_ms": elapsed_ms},
            )
            return QuestionResponse(
                question=cleaned,
                answer=fallback,
                mode=mode_label,
                grounded=False,
                sources=[],
                latency_ms=elapsed_ms,
            )

        prompt = self.build_prompt(cleaned, chunks, mode_text)
        answer = self.llm_provider.generate(prompt)
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)

        if persist_history and self.video_repository is not None:
            self.video_repository.add_history(cleaned, answer, mode_label)

        logger.info(
            "Answered RAG question using %d source chunks in %.2f ms.",
            len(chunks),
            elapsed_ms,
            extra={"latency_ms": elapsed_ms},
        )

        return QuestionResponse(
            question=cleaned,
            answer=answer,
            mode=mode_label,
            grounded=True,
            sources=chunks,
            latency_ms=elapsed_ms,
        )
