"""Transcript chunking service producing configurable ~200-400 word chunks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.services.transcription_service import clean_transcript_text


@dataclass(frozen=True)
class ChunkOutput:
    """Structured transcript chunk preserving source video and timestamp metadata."""

    video_id: str
    number: str
    title: str
    chunk_index: int
    start: float
    end: float
    word_count: int
    text: str


class ChunkingService:
    """Groups Whisper segments into word-bounded chunks with optional overlap."""

    def __init__(
        self,
        *,
        min_words: int = 200,
        max_words: int = 400,
        overlap_words: int = 40,
    ) -> None:
        if min_words <= 0 or max_words < min_words:
            raise ValueError("Invalid chunk word bounds: require 0 < min_words <= max_words.")
        if overlap_words < 0 or overlap_words >= max_words:
            raise ValueError("Invalid overlap_words: require 0 <= overlap_words < max_words.")
        self.min_words = min_words
        self.max_words = max_words
        self.overlap_words = overlap_words

    def chunk_segments(
        self,
        segments: list[dict[str, Any]],
        *,
        video_id: str,
        number: str,
        title: str,
    ) -> list[ChunkOutput]:
        """Build 200-400 word chunks from timestamped Whisper segments."""
        normalized_segments = self._split_oversized_segments(segments)
        if not normalized_segments:
            return []

        chunks: list[ChunkOutput] = []
        buffer: list[dict[str, Any]] = []
        buffer_words = 0

        for seg in normalized_segments:
            seg_words = len(seg["text"].split())
            if buffer and (buffer_words + seg_words > self.max_words) and buffer_words >= self.min_words:
                chunks.append(
                    self._finalize_chunk(
                        buffer,
                        video_id=video_id,
                        number=number,
                        title=title,
                        chunk_index=len(chunks),
                    )
                )
                buffer = self._trailing_overlap_segments(buffer)
                buffer_words = sum(len(item["text"].split()) for item in buffer)

            buffer.append(seg)
            buffer_words += seg_words

            if buffer_words >= self.max_words:
                chunks.append(
                    self._finalize_chunk(
                        buffer,
                        video_id=video_id,
                        number=number,
                        title=title,
                        chunk_index=len(chunks),
                    )
                )
                buffer = self._trailing_overlap_segments(buffer)
                buffer_words = sum(len(item["text"].split()) for item in buffer)

        if buffer:
            # Merge tiny trailing tail into previous chunk if total stays within max_words * 1.25
            if chunks and buffer_words < max(20, self.min_words // 3):
                prev = chunks[-1]
                merged_text = clean_transcript_text(
                    f"{prev.text} {' '.join(item['text'] for item in buffer)}"
                )
                merged_words = len(merged_text.split())
                if merged_words <= int(self.max_words * 1.25):
                    chunks[-1] = ChunkOutput(
                        video_id=prev.video_id,
                        number=prev.number,
                        title=prev.title,
                        chunk_index=prev.chunk_index,
                        start=prev.start,
                        end=round(float(buffer[-1]["end"]), 2),
                        word_count=merged_words,
                        text=merged_text,
                    )
                    return chunks

            chunks.append(
                self._finalize_chunk(
                    buffer,
                    video_id=video_id,
                    number=number,
                    title=title,
                    chunk_index=len(chunks),
                )
            )

        return chunks

    def _split_oversized_segments(self, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Ensure no single segment exceeds `max_words` by splitting proportionally."""
        result: list[dict[str, Any]] = []
        for seg in segments:
            text = clean_transcript_text(str(seg.get("text", "")))
            if not text:
                continue
            start = float(seg.get("start", 0.0))
            end = max(start, float(seg.get("end", start)))
            words = text.split()

            if len(words) <= self.max_words:
                result.append({"start": round(start, 2), "end": round(end, 2), "text": text})
                continue

            total_words = len(words)
            duration = end - start
            for offset in range(0, total_words, self.max_words):
                part_words = words[offset : offset + self.max_words]
                part_start = start + duration * (offset / total_words)
                part_end = start + duration * (min(offset + len(part_words), total_words) / total_words)
                result.append(
                    {
                        "start": round(part_start, 2),
                        "end": round(part_end, 2),
                        "text": " ".join(part_words),
                    }
                )
        return result

    def _trailing_overlap_segments(self, buffer: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if self.overlap_words <= 0 or not buffer:
            return []
        kept: list[dict[str, Any]] = []
        word_sum = 0
        for seg in reversed(buffer):
            seg_len = len(seg["text"].split())
            if word_sum + seg_len > self.overlap_words and kept:
                break
            kept.append(seg)
            word_sum += seg_len
            if word_sum >= self.overlap_words:
                break
        kept.reverse()
        return kept

    @staticmethod
    def _finalize_chunk(
        buffer: list[dict[str, Any]],
        *,
        video_id: str,
        number: str,
        title: str,
        chunk_index: int,
    ) -> ChunkOutput:
        text = clean_transcript_text(" ".join(seg["text"] for seg in buffer))
        return ChunkOutput(
            video_id=video_id,
            number=number,
            title=title,
            chunk_index=chunk_index,
            start=round(float(buffer[0]["start"]), 2),
            end=round(float(buffer[-1]["end"]), 2),
            word_count=len(text.split()),
            text=text,
        )
