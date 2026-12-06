"""Shared pytest fixtures for PyMentor unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from app import create_app
from app.api.dependencies import ServiceContainer
from app.core.config import Settings
from app.repositories.embedding_repository import EmbeddingRepository
from app.repositories.storage_repository import LocalStorageBackend
from app.repositories.video_repository import VideoRepository, create_db_session_factory
from app.services.chunking_service import ChunkingService
from app.services.pipeline_service import PipelineService
from app.services.rag_service import RAGService
from app.services.retrieval_service import RetrievalService
from app.services.transcription_service import TranscriptionService
from app.services.video_service import VideoService
from tests.fakes import FakeEmbeddingProvider, FakeLLMProvider


@pytest.fixture()
def test_settings(tmp_path: Path) -> Settings:
    """Create isolated Settings backed by a temporary directory."""
    return Settings(
        _env_file=None,
        app_env="test",
        secret_key="test-secret-key",
        internal_api_token="",
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        data_dir=tmp_path / "data",
        upload_dir=tmp_path / "data" / "uploads",
        transcripts_dir=tmp_path / "data" / "transcripts",
        processed_dir=tmp_path / "data" / "processed",
        embeddings_dir=tmp_path / "data" / "embeddings",
        storage_dir=tmp_path / "storage",
        embeddings_file=tmp_path / "data" / "embeddings" / "embeddings.joblib",
        embedding_dimension=8,
        chunk_min_words=20,
        chunk_max_words=50,
        chunk_overlap_words=5,
        top_k_retrieval=3,
        similarity_threshold=0.5,
        pipeline_async=False,
    )


@pytest.fixture()
def fake_container(test_settings: Settings, monkeypatch: pytest.MonkeyPatch) -> ServiceContainer:
    """Build an isolated ServiceContainer with mocked Whisper, FFmpeg, and Ollama."""
    test_settings.ensure_directories()
    engine, session_factory = create_db_session_factory(test_settings.database_url)
    video_repo = VideoRepository(engine, session_factory)
    storage = LocalStorageBackend(test_settings.storage_dir)
    embedding_repo = EmbeddingRepository(
        test_settings.embeddings_file,
        expected_dimension=test_settings.embedding_dimension,
    )

    fake_embedder = FakeEmbeddingProvider(dim=test_settings.embedding_dimension)
    fake_llm = FakeLLMProvider()

    # Seed two sample chunks
    seed_texts = [
        "Python lists are ordered mutable collections defined with square brackets.",
        "For loops in Python iterate over tuples, ranges, and dictionaries.",
    ]
    seed_vecs = fake_embedder.embed_texts(seed_texts)
    embedding_repo.append_chunks(
        [
            {
                "video_id": "seed-video-1",
                "number": "1",
                "title": "Python Lists",
                "start": 0.0,
                "end": 15.0,
                "text": seed_texts[0],
                "embedding": seed_vecs[0],
            },
            {
                "video_id": "seed-video-2",
                "number": "2",
                "title": "Python Loops",
                "start": 10.0,
                "end": 30.0,
                "text": seed_texts[1],
                "embedding": seed_vecs[1],
            },
        ]
    )

    video_service = VideoService()
    monkeypatch.setattr(
        video_service,
        "extract_audio",
        lambda video_path, audio_path: audio_path.parent.mkdir(parents=True, exist_ok=True)
        or audio_path.write_bytes(b"fake-mp3-data")
        and audio_path,
    )
    monkeypatch.setattr(video_service, "probe_duration", lambda _path: 42.5)

    transcription_service = TranscriptionService()
    monkeypatch.setattr(
        transcription_service,
        "transcribe",
        lambda _audio_path: {
            "text": "Exception handling in Python uses try and except blocks to catch errors.",
            "language": "en",
            "segments": [
                {
                    "start": 0.0,
                    "end": 12.0,
                    "text": "Exception handling in Python uses try and except blocks to catch runtime errors cleanly.",
                }
            ],
        },
    )

    chunking_service = ChunkingService(
        min_words=test_settings.chunk_min_words,
        max_words=test_settings.chunk_max_words,
        overlap_words=test_settings.chunk_overlap_words,
    )
    retrieval_service = RetrievalService(
        embedding_provider=fake_embedder,
        embedding_repository=embedding_repo,
        default_top_k=test_settings.top_k_retrieval,
        default_similarity_threshold=test_settings.similarity_threshold,
    )
    rag_service = RAGService(
        retrieval_service=retrieval_service,
        llm_provider=fake_llm,
        video_repository=video_repo,
    )
    pipeline_service = PipelineService(
        settings=test_settings,
        storage=storage,
        video_repo=video_repo,
        embedding_repo=embedding_repo,
        video_service=video_service,
        transcription_service=transcription_service,
        chunking_service=chunking_service,
        embedding_service=fake_embedder,
    )

    container = ServiceContainer(
        settings=test_settings,
        db_engine=engine,
        storage=storage,
        video_repo=video_repo,
        embedding_repo=embedding_repo,
        video_service=video_service,
        transcription_service=transcription_service,
        chunking_service=chunking_service,
        embedding_service=fake_embedder,
        retrieval_service=retrieval_service,
        llm_provider=fake_llm,
        rag_service=rag_service,
        pipeline_service=pipeline_service,
    )
    yield container
    container.shutdown()


@pytest.fixture()
def client(test_settings: Settings, fake_container: ServiceContainer):
    """Flask test client wired with isolated fake_container."""
    app = create_app(settings_override=test_settings, container_override=fake_container)
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client
