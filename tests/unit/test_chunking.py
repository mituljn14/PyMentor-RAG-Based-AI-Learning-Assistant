"""Unit tests for transcript cleaning and 200-400 word chunking."""

from __future__ import annotations

from app.services.chunking_service import ChunkingService
from app.services.transcription_service import clean_transcript_text


def test_clean_transcript_text_normalizes_whitespace():
    raw = "  Hello\t\tworld\n\n  this   is   PyMentor\x00!  "
    assert clean_transcript_text(raw) == "Hello world this is PyMentor !"


def test_chunking_groups_segments_into_target_word_range():
    segments = [
        {"start": i * 5.0, "end": (i + 1) * 5.0, "text": " ".join([f"word{i}_{j}" for j in range(50)])}
        for i in range(12)
    ]
    service = ChunkingService(min_words=200, max_words=400, overlap_words=0)
    chunks = service.chunk_segments(segments, video_id="vid-1", number="1", title="Intro")

    assert len(chunks) >= 2
    for chunk in chunks[:-1]:
        assert 200 <= chunk.word_count <= 400
    assert chunks[0].start == 0.0
    assert chunks[-1].end == 60.0
    assert chunks[0].video_id == "vid-1"
    assert chunks[0].title == "Intro"


def test_chunking_splits_oversized_single_segment():
    long_text = " ".join([f"tok{i}" for i in range(450)])
    segments = [{"start": 0.0, "end": 90.0, "text": long_text}]
    service = ChunkingService(min_words=100, max_words=200, overlap_words=0)
    chunks = service.chunk_segments(segments, video_id="vid-2", number="2", title="Long")

    assert len(chunks) == 3
    assert chunks[0].start == 0.0
    assert chunks[-1].end == 90.0
    assert all(c.word_count <= 200 for c in chunks)
