"""Video ingestion pipeline orchestrator with deduplication, status tracking, and retries."""

from __future__ import annotations

import json
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from werkzeug.datastructures import FileStorage

from app.core.config import Settings
from app.core.exceptions import ConflictError, NotFoundError
from app.core.security import validate_video_upload
from app.models.database_models import TranscriptChunk, VideoRecord
from app.models.schemas import VideoStatus
from app.repositories.embedding_repository import EmbeddingRepository
from app.repositories.storage_repository import StorageBackend
from app.repositories.video_repository import VideoRepository
from app.services.chunking_service import ChunkingService
from app.services.embedding_service import EmbeddingProvider
from app.services.transcription_service import TranscriptionService
from app.services.video_service import VideoService

logger = logging.getLogger(__name__)


class PipelineService:
    """Coordinates video upload, FFmpeg extraction, Whisper transcription, chunking, and embedding."""

    def __init__(
        self,
        *,
        settings: Settings,
        storage: StorageBackend,
        video_repo: VideoRepository,
        embedding_repo: EmbeddingRepository,
        video_service: VideoService,
        transcription_service: TranscriptionService,
        chunking_service: ChunkingService,
        embedding_service: EmbeddingProvider,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.video_repo = video_repo
        self.embedding_repo = embedding_repo
        self.video_service = video_service
        self.transcription_service = transcription_service
        self.chunking_service = chunking_service
        self.embedding_service = embedding_service
        self._executor = ThreadPoolExecutor(
            max_workers=settings.pipeline_max_workers,
            thread_name_prefix="pymentor-pipeline",
        )

    def submit_upload(
        self,
        file_storage: FileStorage | None,
        *,
        title: str | None = None,
        number: str | None = None,
    ) -> tuple[VideoRecord, bool]:
        """Validate, store, deduplicate, and enqueue a video for processing.

        Returns:
            Tuple of (VideoRecord, is_duplicate).
        """
        sanitized_name, ext, size_bytes = validate_video_upload(
            file_storage,
            allowed_extensions=self.settings.allowed_extensions_set,
            max_size_bytes=self.settings.max_upload_size_bytes,
        )
        assert file_storage is not None

        video_id = uuid.uuid4().hex
        storage_key = f"uploads/{video_id}{ext}"
        stored_size, file_hash = self.storage.save_stream(file_storage.stream, storage_key)

        existing = self.video_repo.get_video_by_hash(file_hash)
        if existing is not None:
            # Remove duplicate upload file; reuse existing processed record
            self.storage.delete(storage_key)
            logger.info(
                "Duplicate video upload detected (hash=%s); returning existing video %s.",
                file_hash[:12],
                existing.id,
            )
            return existing, True

        stem = Path(sanitized_name).stem
        resolved_title = (title or stem).strip() or stem
        resolved_number = (number or stem).strip() or video_id[:8]

        record = VideoRecord(
            id=video_id,
            number=resolved_number,
            title=resolved_title,
            original_filename=sanitized_name,
            storage_key=storage_key,
            file_hash=file_hash,
            file_size_bytes=stored_size or size_bytes,
            status=VideoStatus.PENDING.value,
            progress=0,
            status_message="Queued for processing",
        )
        self.video_repo.create_video(record)
        self._enqueue(video_id)
        return record, False

    def retry_video(self, video_id: str) -> VideoRecord:
        """Retry processing a failed video."""
        record = self.video_repo.get_video(video_id)
        if record is None:
            raise NotFoundError(f"Video '{video_id}' not found.")
        if record.status not in (VideoStatus.FAILED.value, VideoStatus.PENDING.value):
            raise ConflictError(
                f"Video '{video_id}' cannot be retried from status '{record.status}'."
            )

        updated = self.video_repo.update_video_status(
            video_id,
            status=VideoStatus.PENDING,
            progress=0,
            status_message="Re-queued for processing",
            error_message=None,
            increment_retry=True,
        )
        assert updated is not None
        self._enqueue(video_id)
        return updated

    def delete_video(self, video_id: str) -> None:
        """Delete video metadata, embeddings, and stored media files."""
        record = self.video_repo.get_video(video_id)
        if record is None:
            raise NotFoundError(f"Video '{video_id}' not found.")

        self.embedding_repo.delete_by_video_id(video_id)
        self.storage.delete(record.storage_key)
        if record.audio_storage_key:
            self.storage.delete(record.audio_storage_key)
        if record.transcript_storage_key:
            self.storage.delete(record.transcript_storage_key)
        self.video_repo.delete_video(video_id)

    def _enqueue(self, video_id: str) -> None:
        if self.settings.pipeline_async:
            self._executor.submit(self.process_video, video_id)
        else:
            self.process_video(video_id)

    def process_video(self, video_id: str) -> VideoRecord:
        """Execute full video -> audio -> Whisper -> chunks -> BGE-M3 embedding pipeline."""
        record = self.video_repo.get_video(video_id)
        if record is None:
            raise NotFoundError(f"Video '{video_id}' not found.")

        audio_key = f"audio/{video_id}.mp3"
        transcript_key = f"transcripts/{video_id}.json"
        processed_key = f"processed/{video_id}_chunks.json"

        try:
            # Step 1: Extract Audio with FFmpeg
            self.video_repo.update_video_status(
                video_id,
                status=VideoStatus.EXTRACTING_AUDIO,
                progress=15,
                status_message="Extracting audio track via FFmpeg",
            )
            local_video_path = self.storage.get_local_path(record.storage_key)
            local_audio_path = self.storage.get_local_path(audio_key)
            self.video_service.extract_audio(local_video_path, local_audio_path)
            duration = self.video_service.probe_duration(local_video_path)

            # Step 2: Transcribe with Whisper
            self.video_repo.update_video_status(
                video_id,
                status=VideoStatus.TRANSCRIBING,
                progress=40,
                status_message=f"Transcribing audio with Whisper ({self.settings.whisper_model})",
                audio_storage_key=audio_key,
                duration_seconds=duration,
            )
            transcript = self.transcription_service.transcribe(local_audio_path)
            self.storage.save_bytes(
                json.dumps(transcript, ensure_ascii=False, indent=2).encode("utf-8"),
                transcript_key,
            )

            # Step 3: Chunk Transcript
            self.video_repo.update_video_status(
                video_id,
                status=VideoStatus.CHUNKING,
                progress=65,
                status_message="Splitting transcript into semantic chunks",
                transcript_storage_key=transcript_key,
            )
            chunks = self.chunking_service.chunk_segments(
                transcript.get("segments", []),
                video_id=video_id,
                number=record.number,
                title=record.title,
            )
            if not chunks:
                raise ValueError("Transcription produced no usable text chunks.")

            self.storage.save_bytes(
                json.dumps(
                    [
                        {
                            "chunk_index": c.chunk_index,
                            "start": c.start,
                            "end": c.end,
                            "word_count": c.word_count,
                            "text": c.text,
                        }
                        for c in chunks
                    ],
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8"),
                processed_key,
            )

            # Step 4: Generate BGE-M3 Embeddings & Persist
            self.video_repo.update_video_status(
                video_id,
                status=VideoStatus.EMBEDDING,
                progress=85,
                status_message=f"Generating {self.settings.embedding_model} embeddings for {len(chunks)} chunks",
            )
            vectors = self.embedding_service.embed_texts([c.text for c in chunks])

            # Ensure idempotency on retries by clearing any previous chunks for this video_id
            self.embedding_repo.delete_by_video_id(video_id)
            embedding_rows: list[dict[str, Any]] = [
                {
                    "video_id": video_id,
                    "number": c.number,
                    "title": c.title,
                    "start": c.start,
                    "end": c.end,
                    "text": c.text,
                    "embedding": vec,
                }
                for c, vec in zip(chunks, vectors, strict=True)
            ]
            assigned_ids = self.embedding_repo.append_chunks(embedding_rows)

            db_chunks = [
                TranscriptChunk(
                    video_id=video_id,
                    chunk_index=c.chunk_index,
                    embedding_chunk_id=eid,
                    start_time=c.start,
                    end_time=c.end,
                    word_count=c.word_count,
                    text=c.text,
                    embedding_model=self.settings.embedding_model,
                )
                for c, eid in zip(chunks, assigned_ids, strict=True)
            ]
            self.video_repo.replace_chunks(video_id, db_chunks)

            completed = self.video_repo.update_video_status(
                video_id,
                status=VideoStatus.COMPLETED,
                progress=100,
                status_message=f"Ready ({len(chunks)} chunks indexed)",
                chunk_count=len(chunks),
            )
            logger.info(
                "Video pipeline completed successfully (%d chunks).",
                len(chunks),
                extra={"video_id": video_id},
            )
            assert completed is not None
            return completed

        except Exception as exc:
            logger.exception("Video pipeline failed for %s: %s", video_id, exc)
            failed = self.video_repo.update_video_status(
                video_id,
                status=VideoStatus.FAILED,
                progress=0,
                status_message="Processing failed",
                error_message=str(exc),
            )
            assert failed is not None
            return failed

    def shutdown(self, wait: bool = False) -> None:
        """Gracefully shut down the background worker pool."""
        self._executor.shutdown(wait=wait)
