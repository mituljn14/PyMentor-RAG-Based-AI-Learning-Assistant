"""SQLAlchemy repository for video metadata, transcript chunks, and chat history."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from sqlalchemy import create_engine, delete, event, select, text, update
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.models.database_models import Base, QueryHistory, TranscriptChunk, VideoRecord
from app.models.schemas import VideoStatus


def create_db_session_factory(database_url: str) -> tuple[Engine, sessionmaker[Session]]:
    """Create SQLAlchemy engine and session factory for SQLite or PostgreSQL."""
    connect_args: dict[str, object] = {}
    if database_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
        # Ensure parent directory exists for file-backed SQLite databases
        if database_url.startswith("sqlite:///") and not database_url.endswith(":memory:"):
            db_path = Path(database_url.replace("sqlite:///", "", 1))
            db_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )

    if database_url.startswith("sqlite"):

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragmas(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
    return engine, session_factory


class VideoRepository:
    """Data-access layer for videos, transcript chunks, and chat history."""

    def __init__(self, engine: Engine, session_factory: sessionmaker[Session]) -> None:
        self._engine = engine
        self._session_factory = session_factory

    @contextmanager
    def session_scope(self) -> Iterator[Session]:
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def ping(self) -> bool:
        with self._engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True

    # ---- Video operations ----

    def create_video(self, video: VideoRecord) -> VideoRecord:
        with self.session_scope() as session:
            session.add(video)
            session.flush()
            session.refresh(video)
            return video

    def get_video(self, video_id: str) -> VideoRecord | None:
        with self.session_scope() as session:
            return session.get(VideoRecord, video_id)

    def get_video_by_hash(self, file_hash: str) -> VideoRecord | None:
        with self.session_scope() as session:
            stmt = select(VideoRecord).where(VideoRecord.file_hash == file_hash)
            return session.scalar(stmt)

    def list_videos(self, limit: int = 100) -> list[VideoRecord]:
        with self.session_scope() as session:
            stmt = select(VideoRecord).order_by(VideoRecord.created_at.desc()).limit(limit)
            return list(session.scalars(stmt).all())

    def update_video_status(
        self,
        video_id: str,
        *,
        status: VideoStatus | str,
        progress: int,
        status_message: str,
        error_message: str | None = None,
        audio_storage_key: str | None = None,
        transcript_storage_key: str | None = None,
        duration_seconds: float | None = None,
        chunk_count: int | None = None,
        increment_retry: bool = False,
    ) -> VideoRecord | None:
        status_value = status.value if isinstance(status, VideoStatus) else status
        with self.session_scope() as session:
            video = session.get(VideoRecord, video_id)
            if video is None:
                return None
            video.status = status_value
            video.progress = max(0, min(100, progress))
            video.status_message = status_message
            video.error_message = error_message
            if audio_storage_key is not None:
                video.audio_storage_key = audio_storage_key
            if transcript_storage_key is not None:
                video.transcript_storage_key = transcript_storage_key
            if duration_seconds is not None:
                video.duration_seconds = duration_seconds
            if chunk_count is not None:
                video.chunk_count = chunk_count
            if increment_retry:
                video.retry_count += 1
            session.flush()
            session.refresh(video)
            return video

    def delete_video(self, video_id: str) -> VideoRecord | None:
        with self.session_scope() as session:
            video = session.get(VideoRecord, video_id)
            if video is None:
                return None
            session.delete(video)
            return video

    def replace_chunks(self, video_id: str, chunks: list[TranscriptChunk]) -> None:
        with self.session_scope() as session:
            session.execute(delete(TranscriptChunk).where(TranscriptChunk.video_id == video_id))
            session.add_all(chunks)

    def mark_interrupted_jobs_failed(self) -> int:
        """Mark any in-flight video jobs left over from a prior crash/restart as failed."""
        in_flight = (
            VideoStatus.EXTRACTING_AUDIO.value,
            VideoStatus.TRANSCRIBING.value,
            VideoStatus.CHUNKING.value,
            VideoStatus.EMBEDDING.value,
        )
        with self.session_scope() as session:
            result = session.execute(
                update(VideoRecord)
                .where(VideoRecord.status.in_(in_flight))
                .values(
                    status=VideoStatus.FAILED.value,
                    progress=0,
                    status_message="Interrupted by worker restart; ready to retry",
                    error_message="Processing was interrupted before completion.",
                )
            )
            return int(result.rowcount or 0)

    # ---- Query History operations ----

    def add_history(self, question: str, answer: str, mode: str) -> QueryHistory:
        entry = QueryHistory(
            question=question,
            answer=answer,
            mode=mode,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )
        with self.session_scope() as session:
            session.add(entry)
            session.flush()
            session.refresh(entry)
            return entry

    def list_history(self, limit: int = 20) -> list[QueryHistory]:
        with self.session_scope() as session:
            stmt = select(QueryHistory).order_by(QueryHistory.id.desc()).limit(limit)
            return list(session.scalars(stmt).all())

    def delete_history_entry(self, entry_id: int) -> bool:
        with self.session_scope() as session:
            entry = session.get(QueryHistory, entry_id)
            if entry is None:
                return False
            session.delete(entry)
            return True

    def clear_history(self) -> int:
        with self.session_scope() as session:
            result = session.execute(delete(QueryHistory))
            return int(result.rowcount or 0)
