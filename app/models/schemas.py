"""Pydantic v2 request and response schemas for PyMentor APIs."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class VideoStatus(str, Enum):
    PENDING = "pending"
    EXTRACTING_AUDIO = "extracting_audio"
    TRANSCRIBING = "transcribing"
    CHUNKING = "chunking"
    EMBEDDING = "embedding"
    COMPLETED = "completed"
    FAILED = "failed"


class VideoResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    number: str
    title: str
    original_filename: str
    file_size_bytes: int
    duration_seconds: float | None = None
    status: VideoStatus
    progress: int
    status_message: str
    error_message: str | None = None
    retry_count: int = 0
    chunk_count: int = 0
    created_at: datetime
    updated_at: datetime


class VideoListResponse(BaseModel):
    videos: list[VideoResponse]
    total: int


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    similarity_threshold: float | None = Field(default=None, ge=-1.0, le=1.0)
    mode: str | None = Field(default=None, pattern="^(auto|detailed|concise)$")
    persist_history: bool = True

    @field_validator("question")
    @classmethod
    def strip_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("Question must contain at least 2 non-whitespace characters.")
        return cleaned


class RetrievedChunk(BaseModel):
    chunk_id: int | str
    video_id: str | None = None
    number: str
    title: str
    start: float
    end: float
    text: str
    similarity_score: float


class QuestionResponse(BaseModel):
    question: str
    answer: str
    mode: str
    grounded: bool
    sources: list[RetrievedChunk]
    latency_ms: float


class HistoryEntryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    question: str
    answer: str
    mode: str | None = None
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    app: str
    environment: str
    checks: dict[str, Any] = Field(default_factory=dict)
