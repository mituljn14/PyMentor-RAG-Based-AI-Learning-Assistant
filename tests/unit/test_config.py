"""Unit tests for Settings and environment configuration loading."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.core.config import Settings, clear_settings_cache, get_settings


def test_settings_defaults():
    cfg = Settings(_env_file=None)
    assert cfg.app_name == "PyMentor"
    assert cfg.whisper_model == "large-v2"
    assert cfg.embedding_model == "bge-m3"
    assert cfg.llm_model == "llama3.2"
    assert cfg.chunk_min_words == 200
    assert cfg.chunk_max_words == 400
    assert cfg.top_k_retrieval == 5


def test_settings_env_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama:11434/")
    monkeypatch.setenv("TOP_K_RETRIEVAL", "8")
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.45")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))

    clear_settings_cache()
    cfg = get_settings()
    assert cfg.ollama_base_url == "http://ollama:11434"
    assert cfg.top_k_retrieval == 8
    assert cfg.similarity_threshold == 0.45
    assert cfg.log_level == "DEBUG"
    clear_settings_cache()


def test_settings_invalid_chunk_bounds():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_min_words=300, chunk_max_words=150)


def test_settings_invalid_log_level():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="TRACE")
