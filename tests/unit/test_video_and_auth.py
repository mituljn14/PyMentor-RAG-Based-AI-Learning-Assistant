"""Unit tests for FFmpeg VideoService, TranscriptionService errors, and internal auth middleware."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from app import create_app
from app.core.config import Settings
from app.core.exceptions import FFmpegNotFoundError, TranscriptionError, VideoProcessingError
from app.services.transcription_service import TranscriptionService
from app.services.video_service import VideoService


def test_video_service_raises_when_ffmpeg_missing(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("app.services.video_service.shutil.which", lambda _bin: None)
    service = VideoService(ffmpeg_binary="missing-ffmpeg")
    with pytest.raises(FFmpegNotFoundError):
        service.check_ffmpeg()


def test_video_service_raises_on_corrupt_video(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    video_file = tmp_path / "corrupt.mp4"
    video_file.write_bytes(b"corrupt")
    audio_file = tmp_path / "out.mp3"

    monkeypatch.setattr("app.services.video_service.shutil.which", lambda _bin: "/usr/bin/ffmpeg")
    monkeypatch.setattr(
        "app.services.video_service.subprocess.run",
        lambda *args, **kwargs: subprocess.CompletedProcess(args[0], returncode=1, stderr="Invalid data"),
    )

    service = VideoService()
    with pytest.raises(VideoProcessingError):
        service.extract_audio(video_file, audio_file)


def test_video_service_extract_audio_success(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    video_file = tmp_path / "ok.mp4"
    video_file.write_bytes(b"video")
    audio_file = tmp_path / "out.mp3"

    monkeypatch.setattr("app.services.video_service.shutil.which", lambda _bin: "/usr/bin/ffmpeg")

    def fake_run(cmd, **_kwargs):
        Path(cmd[-1]).write_bytes(b"mp3-bytes")
        return subprocess.CompletedProcess(cmd, returncode=0, stderr="")

    monkeypatch.setattr("app.services.video_service.subprocess.run", fake_run)
    service = VideoService()
    out = service.extract_audio(video_file, audio_file)
    assert out == audio_file
    assert audio_file.exists()


def test_transcription_raises_when_audio_missing(tmp_path: Path):
    service = TranscriptionService()
    with pytest.raises(TranscriptionError):
        service.transcribe(tmp_path / "nonexistent.mp3")


def test_internal_auth_middleware_protects_api_routes(test_settings: Settings, fake_container):
    secured_settings = Settings(
        app_env="test",
        secret_key=test_settings.secret_key,
        database_url=test_settings.database_url,
        data_dir=test_settings.data_dir,
        upload_dir=test_settings.upload_dir,
        transcripts_dir=test_settings.transcripts_dir,
        processed_dir=test_settings.processed_dir,
        embeddings_dir=test_settings.embeddings_dir,
        storage_dir=test_settings.storage_dir,
        embeddings_file=test_settings.embeddings_file,
        embedding_dimension=test_settings.embedding_dimension,
        chunk_min_words=test_settings.chunk_min_words,
        chunk_max_words=test_settings.chunk_max_words,
        chunk_overlap_words=test_settings.chunk_overlap_words,
        internal_api_token="super-secret-internal-token",
    )
    app = create_app(settings_override=secured_settings, container_override=fake_container)
    with app.test_client() as client:
        # Health endpoints remain open for Docker/Nginx probes
        assert client.get("/health").status_code == 200
        # Missing token blocked
        assert client.get("/api/v1/videos").status_code == 401
        # Wrong token blocked
        assert (
            client.get("/api/v1/videos", headers={"X-Internal-Token": "wrong"}).status_code == 401
        )
        # Valid token allowed
        assert (
            client.get(
                "/api/v1/videos",
                headers={"X-Internal-Token": "super-secret-internal-token"},
            ).status_code
            == 200
        )


def test_persist_history_false_avoids_duplicate_sqlite_write(client, fake_container):
    resp = client.post(
        "/api/v1/questions",
        json={"question": "What is a Python list?", "persist_history": False},
    )
    assert resp.status_code == 200
    assert len(fake_container.video_repo.list_history()) == 0


def test_mark_interrupted_jobs_failed_recovers_stuck_videos(fake_container):
    from app.models.database_models import VideoRecord
    from app.models.schemas import VideoStatus

    rec = VideoRecord(
        id="stuck-vid-1",
        number="1",
        title="Stuck Video",
        original_filename="stuck.mp4",
        storage_key="uploads/stuck.mp4",
        file_hash="abc123stuck",
        file_size_bytes=100,
        status=VideoStatus.TRANSCRIBING.value,
        progress=40,
        status_message="Transcribing",
    )
    fake_container.video_repo.create_video(rec)
    updated = fake_container.video_repo.mark_interrupted_jobs_failed()
    assert updated == 1
    recovered = fake_container.video_repo.get_video("stuck-vid-1")
    assert recovered is not None
    assert recovered.status == VideoStatus.FAILED.value
