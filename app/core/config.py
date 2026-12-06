"""Application configuration backed by environment variables and .env files."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "PyMentor"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    debug: bool = False
    secret_key: str = "dev-insecure-change-me"
    host: str = Field(default="0.0.0.0", validation_alias=AliasChoices("HOST", "APP_HOST"))
    port: int = Field(default=5000, validation_alias=AliasChoices("PORT", "APP_PORT"))
    log_level: str = "INFO"
    log_format: Literal["text", "json"] = "text"
    internal_api_token: str = ""

    # CORS
    cors_origins: str = ""

    # Database
    database_url: str = "sqlite:///./data/pymentor.db"

    # Storage & Directories
    storage_backend: Literal["local", "azure_blob"] = "local"
    data_dir: Path = Path("./data")
    upload_dir: Path = Path("./data/uploads")
    transcripts_dir: Path = Path("./data/transcripts")
    processed_dir: Path = Path("./data/processed")
    embeddings_dir: Path = Path("./data/embeddings")
    storage_dir: Path = Path("./storage")
    embeddings_file: Path = Path("./data/embeddings/embeddings.joblib")

    # Upload validation
    max_upload_size_mb: int = Field(
        default=500,
        ge=1,
        le=5120,
        validation_alias=AliasChoices("MAX_UPLOAD_SIZE_MB", "MAX_UPLOAD_SIZE"),
    )
    allowed_video_extensions: str = ".mp4,.mkv,.avi,.mov,.webm,.m4v"

    # FFmpeg & Whisper
    ffmpeg_binary: str = "ffmpeg"
    whisper_model: str = "large-v2"
    whisper_device: str = "cpu"
    whisper_language: str = ""
    whisper_task: Literal["transcribe", "translate"] = "transcribe"

    # Chunking
    chunk_min_words: int = Field(default=200, ge=20, le=2000)
    chunk_max_words: int = Field(default=400, ge=50, le=4000)
    chunk_overlap_words: int = Field(default=40, ge=0, le=500)

    # Ollama & RAG
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "bge-m3"
    embedding_dimension: int = Field(default=1024, ge=1)
    embedding_batch_size: int = Field(default=32, ge=1, le=256)
    llm_model: str = Field(default="llama3.2", validation_alias=AliasChoices("LLM_MODEL", "OLLAMA_MODEL"))
    llm_temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64, le=8192)
    ollama_timeout_seconds: int = Field(default=120, ge=5, le=600)

    # Retrieval
    top_k_retrieval: int = Field(
        default=5,
        ge=1,
        le=50,
        validation_alias=AliasChoices("TOP_K_RETRIEVAL", "TOP_K"),
    )
    similarity_threshold: float = Field(default=0.30, ge=-1.0, le=1.0)

    # Worker
    pipeline_max_workers: int = Field(default=1, ge=1, le=8)
    pipeline_async: bool = True

    # Azure optional integrations
    azure_storage_account_url: str = ""
    azure_storage_container: str = "pymentor-media"
    azure_key_vault_url: str = ""

    @field_validator("log_level")
    @classmethod
    def normalize_log_level(cls, value: str) -> str:
        allowed = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
        upper = value.strip().upper()
        if upper not in allowed:
            raise ValueError(f"LOG_LEVEL must be one of {sorted(allowed)}")
        return upper

    @field_validator("chunk_max_words")
    @classmethod
    def validate_chunk_bounds(cls, value: int, info) -> int:
        min_words = info.data.get("chunk_min_words", 200)
        if value < min_words:
            raise ValueError("CHUNK_MAX_WORDS must be >= CHUNK_MIN_WORDS")
        return value

    @field_validator("ollama_base_url")
    @classmethod
    def strip_trailing_slash(cls, value: str) -> str:
        return value.strip().rstrip("/")

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {
            ext.strip().lower() if ext.strip().startswith(".") else f".{ext.strip().lower()}"
            for ext in self.allowed_video_extensions.split(",")
            if ext.strip()
        }

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    def ensure_directories(self) -> None:
        """Create required local runtime directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.upload_dir,
            self.transcripts_dir,
            self.processed_dir,
            self.embeddings_dir,
            self.storage_dir,
        ):
            Path(directory).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.ensure_directories()
    return settings


def clear_settings_cache() -> None:
    """Clear cached settings (useful in tests)."""
    get_settings.cache_clear()
