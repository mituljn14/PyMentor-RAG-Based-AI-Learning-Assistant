"""Dependency injection container for PyMentor services and repositories."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from flask import current_app
from sqlalchemy.engine import Engine

from app.core.config import Settings, get_settings
from app.repositories.embedding_repository import EmbeddingRepository
from app.repositories.storage_repository import (
    AzureBlobStorageBackend,
    LocalStorageBackend,
    StorageBackend,
)
from app.repositories.video_repository import VideoRepository, create_db_session_factory
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingProvider, OllamaEmbeddingService
from app.services.pipeline_service import PipelineService
from app.services.rag_service import LLMProvider, OllamaLLMProvider, RAGService
from app.services.retrieval_service import RetrievalService
from app.services.transcription_service import TranscriptionService
from app.services.video_service import VideoService


@dataclass
class ServiceContainer:
    """Holds application-scoped dependencies wired together at startup."""

    settings: Settings
    db_engine: Engine
    storage: StorageBackend
    video_repo: VideoRepository
    embedding_repo: EmbeddingRepository
    video_service: VideoService
    transcription_service: TranscriptionService
    chunking_service: ChunkingService
    embedding_service: EmbeddingProvider
    retrieval_service: RetrievalService
    llm_provider: LLMProvider
    rag_service: RAGService
    pipeline_service: PipelineService

    def shutdown(self) -> None:
        self.pipeline_service.shutdown(wait=False)
        self.db_engine.dispose()


def build_container(settings: Settings | None = None) -> ServiceContainer:
    """Construct and wire the default production/development dependency container."""
    cfg = settings or get_settings()
    cfg.ensure_directories()

    engine, session_factory = create_db_session_factory(cfg.database_url)
    video_repo = VideoRepository(engine, session_factory)
    video_repo.mark_interrupted_jobs_failed()

    if cfg.storage_backend == "azure_blob":
        storage: StorageBackend = AzureBlobStorageBackend(
            account_url=cfg.azure_storage_account_url,
            container_name=cfg.azure_storage_container,
            scratch_dir=cfg.storage_dir,
        )
    else:
        storage = LocalStorageBackend(cfg.storage_dir)

    fallback_embeddings = Path("embeddings.joblib") if cfg.embeddings_file != Path("embeddings.joblib") else None
    embedding_repo = EmbeddingRepository(
        cfg.embeddings_file,
        expected_dimension=cfg.embedding_dimension,
        fallback_path=fallback_embeddings,
    )
    # Preload existing embeddings on startup so dimension/corruption issues surface early
    embedding_repo.load()

    video_service = VideoService(ffmpeg_binary=cfg.ffmpeg_binary)
    transcription_service = TranscriptionService(
        model_name=cfg.whisper_model,
        device=cfg.whisper_device,
        language=cfg.whisper_language,
        task=cfg.whisper_task,
    )
    chunking_service = ChunkingService(
        min_words=cfg.chunk_min_words,
        max_words=cfg.chunk_max_words,
        overlap_words=cfg.chunk_overlap_words,
    )
    embedding_service = OllamaEmbeddingService(
        base_url=cfg.ollama_base_url,
        model=cfg.embedding_model,
        expected_dimension=cfg.embedding_dimension,
        batch_size=cfg.embedding_batch_size,
        timeout_seconds=cfg.ollama_timeout_seconds,
    )
    retrieval_service = RetrievalService(
        embedding_provider=embedding_service,
        embedding_repository=embedding_repo,
        default_top_k=cfg.top_k_retrieval,
        default_similarity_threshold=cfg.similarity_threshold,
    )
    llm_provider = OllamaLLMProvider(
        base_url=cfg.ollama_base_url,
        model=cfg.llm_model,
        temperature=cfg.llm_temperature,
        max_tokens=cfg.llm_max_tokens,
        timeout_seconds=cfg.ollama_timeout_seconds,
    )
    rag_service = RAGService(
        retrieval_service=retrieval_service,
        llm_provider=llm_provider,
        video_repository=video_repo,
    )
    pipeline_service = PipelineService(
        settings=cfg,
        storage=storage,
        video_repo=video_repo,
        embedding_repo=embedding_repo,
        video_service=video_service,
        transcription_service=transcription_service,
        chunking_service=chunking_service,
        embedding_service=embedding_service,
    )

    return ServiceContainer(
        settings=cfg,
        db_engine=engine,
        storage=storage,
        video_repo=video_repo,
        embedding_repo=embedding_repo,
        video_service=video_service,
        transcription_service=transcription_service,
        chunking_service=chunking_service,
        embedding_service=embedding_service,
        retrieval_service=retrieval_service,
        llm_provider=llm_provider,
        rag_service=rag_service,
        pipeline_service=pipeline_service,
    )


def get_container() -> ServiceContainer:
    """Retrieve the active ServiceContainer from the current Flask application."""
    return current_app.extensions["pymentor_container"]
