"""Video processing service using FFmpeg for audio extraction and inspection."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from app.core.exceptions import FFmpegNotFoundError, VideoProcessingError
from app.utils.file_utils import ensure_dir

logger = logging.getLogger(__name__)


class VideoService:
    """Extracts audio tracks from uploaded videos via FFmpeg."""

    def __init__(self, ffmpeg_binary: str = "ffmpeg", timeout_seconds: int = 600) -> None:
        self.ffmpeg_binary = ffmpeg_binary
        self.timeout_seconds = timeout_seconds

    def check_ffmpeg(self) -> str:
        """Verify FFmpeg is installed and return the resolved executable path."""
        resolved = shutil.which(self.ffmpeg_binary)
        if not resolved:
            raise FFmpegNotFoundError(
                f"FFmpeg binary '{self.ffmpeg_binary}' was not found on PATH. "
                "Please install FFmpeg to process uploaded videos."
            )
        return resolved

    def extract_audio(self, video_path: Path, output_audio_path: Path) -> Path:
        """Extract an MP3 audio track from `video_path` into `output_audio_path`."""
        ffmpeg_exe = self.check_ffmpeg()
        if not video_path.exists():
            raise VideoProcessingError(f"Input video file does not exist: {video_path}")

        ensure_dir(output_audio_path.parent)
        cmd = [
            ffmpeg_exe,
            "-y",
            "-i",
            str(video_path),
            "-vn",
            "-acodec",
            "libmp3lame",
            "-q:a",
            "4",
            str(output_audio_path),
        ]

        logger.info("Extracting audio via FFmpeg: %s -> %s", video_path.name, output_audio_path.name)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise VideoProcessingError(
                f"FFmpeg timed out after {self.timeout_seconds}s while processing '{video_path.name}'."
            ) from exc
        except OSError as exc:
            raise VideoProcessingError(f"Failed to execute FFmpeg: {exc}") from exc

        if proc.returncode != 0 or not output_audio_path.exists() or output_audio_path.stat().st_size == 0:
            stderr_tail = (proc.stderr or "").strip().splitlines()[-5:]
            detail = " | ".join(stderr_tail) if stderr_tail else f"exit code {proc.returncode}"
            raise VideoProcessingError(
                f"FFmpeg failed to extract audio from '{video_path.name}'. The file may be corrupted "
                f"or contain no audio stream. Details: {detail}"
            )

        return output_audio_path

    def probe_duration(self, media_path: Path) -> float | None:
        """Return media duration in seconds via ffprobe if available, else None."""
        ffprobe_bin = shutil.which("ffprobe")
        if not ffprobe_bin or not media_path.exists():
            return None
        try:
            proc = subprocess.run(
                [
                    ffprobe_bin,
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(media_path),
                ],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return round(float(proc.stdout.strip()), 2)
        except (subprocess.SubprocessError, ValueError, OSError):
            return None
        return None
