"""Speech-to-text transcription service backed by OpenAI Whisper."""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Any

from app.core.exceptions import TranscriptionError

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


def clean_transcript_text(text: str) -> str:
    """Normalize whitespace and strip control characters from transcript text."""
    cleaned = "".join(ch if ch.isprintable() or ch in ("\n", "\t") else " " for ch in (text or ""))
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


class TranscriptionService:
    """Lazy-loading Whisper transcription wrapper with transcript cleaning."""

    def __init__(
        self,
        model_name: str = "large-v2",
        device: str = "cpu",
        language: str = "",
        task: str = "transcribe",
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.language = language.strip() or None
        self.task = task
        self._model: Any = None
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model

            # Preserve legacy OpenMP workaround for Windows/CPU environments
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            try:
                import whisper
            except ImportError as exc:
                raise TranscriptionError(
                    "The 'openai-whisper' package is not installed. "
                    "Install it with `pip install openai-whisper` to transcribe videos."
                ) from exc

            logger.info("Loading Whisper model '%s' on device '%s'...", self.model_name, self.device)
            try:
                self._model = whisper.load_model(self.model_name, device=self.device)
            except Exception as exc:
                raise TranscriptionError(
                    f"Failed to load Whisper model '{self.model_name}': {exc}"
                ) from exc
            return self._model

    def transcribe(self, audio_path: Path) -> dict[str, Any]:
        """Transcribe an audio file and return cleaned full text and timestamped segments."""
        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found for transcription: {audio_path}")

        model = self._get_model()
        kwargs: dict[str, Any] = {
            "audio": str(audio_path),
            "task": self.task,
            "word_timestamps": False,
        }
        if self.language:
            kwargs["language"] = self.language

        logger.info("Transcribing '%s' using Whisper '%s'...", audio_path.name, self.model_name)
        try:
            result = model.transcribe(**kwargs)
        except Exception as exc:
            raise TranscriptionError(f"Whisper transcription failed for '{audio_path.name}': {exc}") from exc

        cleaned_segments: list[dict[str, Any]] = []
        for seg in result.get("segments", []):
            text = clean_transcript_text(str(seg.get("text", "")))
            if not text:
                continue
            start = round(float(seg.get("start", 0.0)), 2)
            end = round(float(seg.get("end", start)), 2)
            if end < start:
                end = start
            cleaned_segments.append({"start": start, "end": end, "text": text})

        full_text = clean_transcript_text(str(result.get("text", "")))
        if not full_text and cleaned_segments:
            full_text = " ".join(s["text"] for s in cleaned_segments)

        return {
            "text": full_text,
            "language": result.get("language", self.language or "unknown"),
            "segments": cleaned_segments,
        }
