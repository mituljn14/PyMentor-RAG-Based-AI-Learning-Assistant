"""Semantic retrieval service using normalized cosine similarity."""

from __future__ import annotations

import logging

from app.core.exceptions import ValidationError
from app.models.schemas import RetrievedChunk
from app.repositories.embedding_repository import EmbeddingRepository
from app.services.embedding_service import EmbeddingProvider
from app.utils.similarity import cosine_similarity_batch

logger = logging.getLogger(__name__)


class RetrievalService:
    """Retrieves top-k relevant video transcript chunks for a user query."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        embedding_repository: EmbeddingRepository,
        *,
        default_top_k: int = 5,
        default_similarity_threshold: float = 0.30,
    ) -> None:
        self.embedding_provider = embedding_provider
        self.embedding_repository = embedding_repository
        self.default_top_k = default_top_k
        self.default_similarity_threshold = default_similarity_threshold

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Embed `query` and return top-k chunks exceeding `similarity_threshold`."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValidationError("Query cannot be empty.")

        matrix, records = self.embedding_repository.get_normalized_index()
        if matrix is None or not records:
            logger.info("Vector index is empty; returning no retrieved chunks.")
            return []

        k = top_k if top_k is not None else self.default_top_k
        threshold = (
            similarity_threshold
            if similarity_threshold is not None
            else self.default_similarity_threshold
        )

        query_vec = self.embedding_provider.embed_query(cleaned_query)
        scores = cosine_similarity_batch(query_vec, matrix, matrix_is_normalized=True)

        limit = min(max(1, k), len(records))
        top_indices = scores.argsort()[::-1][:limit]

        results: list[RetrievedChunk] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score < threshold:
                continue
            rec = records[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=rec.get("chunk_id", int(idx)),
                    video_id=rec.get("video_id"),
                    number=str(rec.get("number", "")),
                    title=str(rec.get("title", "")),
                    start=round(float(rec.get("start", 0.0)), 2),
                    end=round(float(rec.get("end", 0.0)), 2),
                    text=str(rec.get("text", "")),
                    similarity_score=round(score, 4),
                )
            )

        logger.debug(
            "Retrieved %d/%d chunks above threshold %.2f for query.",
            len(results),
            limit,
            threshold,
        )
        return results
