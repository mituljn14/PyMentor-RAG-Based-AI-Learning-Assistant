"""Joblib/NumPy embedding repository compatible with legacy embeddings.joblib."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from app.core.exceptions import EmbeddingDimensionError, EmbeddingError
from app.utils.file_utils import ensure_dir
from app.utils.similarity import normalize_vectors

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["number", "title", "start", "end", "text", "chunk_id", "embedding"]


class EmbeddingRepository:
    """Thread-safe vector index backed by Joblib DataFrame & normalized NumPy matrix."""

    def __init__(
        self,
        embeddings_path: Path,
        *,
        expected_dimension: int = 1024,
        fallback_path: Path | None = None,
    ) -> None:
        self.embeddings_path = Path(embeddings_path)
        self.expected_dimension = expected_dimension
        self.fallback_path = Path(fallback_path) if fallback_path else None
        self._lock = threading.RLock()

        self._df: pd.DataFrame | None = None
        self._normalized_matrix: np.ndarray | None = None
        self._records: list[dict[str, Any]] | None = None

    def _resolve_load_path(self) -> Path | None:
        if self.embeddings_path.exists():
            return self.embeddings_path
        if self.fallback_path and self.fallback_path.exists():
            logger.info(
                "Primary embeddings file '%s' not found; falling back to '%s'.",
                self.embeddings_path,
                self.fallback_path,
            )
            return self.fallback_path
        return None

    def _empty_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(columns=[*REQUIRED_COLUMNS, "video_id"])

    def load(self, *, force_reload: bool = False) -> pd.DataFrame:
        """Load and validate embeddings DataFrame into memory with normalized vector cache."""
        with self._lock:
            if self._df is not None and not force_reload:
                return self._df

            load_path = self._resolve_load_path()
            if load_path is None:
                logger.warning(
                    "No embeddings file found at '%s'; starting with an empty vector index.",
                    self.embeddings_path,
                )
                self._df = self._empty_dataframe()
                self._normalized_matrix = None
                self._records = []
                return self._df

            try:
                loaded = joblib.load(load_path)
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embeddings file '{load_path}': {exc}"
                ) from exc

            if not isinstance(loaded, pd.DataFrame):
                raise EmbeddingError(
                    f"Corrupt embeddings file '{load_path}': expected pandas DataFrame."
                )

            missing_cols = [col for col in REQUIRED_COLUMNS if col not in loaded.columns]
            if missing_cols:
                raise EmbeddingError(
                    f"Embeddings file '{load_path}' missing required columns: {missing_cols}"
                )

            df = loaded.copy()
            if "video_id" not in df.columns:
                df["video_id"] = None

            df = df.dropna(subset=["embedding", "text"]).reset_index(drop=True)
            self._df = df
            self._rebuild_cache()

            logger.info(
                "Loaded %d embedding chunks (dim=%s) from '%s'.",
                len(self._df),
                self.dimension(),
                load_path,
            )
            return self._df

    def _rebuild_cache(self) -> None:
        assert self._df is not None
        if self._df.empty:
            self._normalized_matrix = None
            self._records = []
            return

        try:
            raw_matrix = np.vstack(self._df["embedding"].to_numpy()).astype(np.float32)
        except Exception as exc:
            raise EmbeddingError(f"Failed to stack embedding vectors: {exc}") from exc

        if raw_matrix.ndim != 2 or raw_matrix.shape[1] == 0:
            raise EmbeddingError("Stored embeddings have invalid matrix shape.")

        if self.expected_dimension and raw_matrix.shape[1] != self.expected_dimension:
            raise EmbeddingDimensionError(
                f"Loaded embedding dimension ({raw_matrix.shape[1]}) does not match "
                f"configured dimension ({self.expected_dimension}).",
                details={
                    "loaded_dim": int(raw_matrix.shape[1]),
                    "expected_dim": self.expected_dimension,
                },
            )

        self._normalized_matrix = normalize_vectors(raw_matrix)
        meta_cols = [c for c in ("chunk_id", "video_id", "number", "title", "start", "end", "text") if c in self._df.columns]
        self._records = self._df[meta_cols].to_dict(orient="records")

    def count(self) -> int:
        with self._lock:
            df = self.load()
            return len(df)

    def dimension(self) -> int | None:
        with self._lock:
            self.load()
            if self._normalized_matrix is None:
                return None
            return int(self._normalized_matrix.shape[1])

    def get_normalized_index(self) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
        """Return cached (L2-normalized embedding matrix, chunk metadata records)."""
        with self._lock:
            self.load()
            return self._normalized_matrix, self._records or []

    def append_chunks(self, chunk_rows: list[dict[str, Any]]) -> list[int]:
        """Append new embedded chunks, validate dimensions, and persist atomically."""
        if not chunk_rows:
            return []

        with self._lock:
            df = self.load()
            next_chunk_id = int(df["chunk_id"].max()) + 1 if not df.empty else 0

            normalized_rows: list[dict[str, Any]] = []
            assigned_ids: list[int] = []

            for row in chunk_rows:
                emb = np.asarray(row["embedding"], dtype=np.float32)
                if emb.ndim != 1 or emb.size == 0:
                    raise EmbeddingError("Each chunk embedding must be a non-empty 1D vector.")
                if self.expected_dimension and emb.shape[0] != self.expected_dimension:
                    raise EmbeddingDimensionError(
                        f"Chunk embedding dimension ({emb.shape[0]}) != expected ({self.expected_dimension})."
                    )
                if not np.all(np.isfinite(emb)):
                    raise EmbeddingError("Chunk embedding contains NaN or Inf values.")

                cid = row.get("chunk_id")
                if cid is None:
                    cid = next_chunk_id
                    next_chunk_id += 1
                assigned_ids.append(int(cid))

                normalized_rows.append(
                    {
                        "chunk_id": int(cid),
                        "video_id": row.get("video_id"),
                        "number": str(row.get("number", "")),
                        "title": str(row.get("title", "")),
                        "start": float(row.get("start", 0.0)),
                        "end": float(row.get("end", 0.0)),
                        "text": str(row["text"]),
                        "embedding": emb.tolist(),
                    }
                )

            new_df = pd.DataFrame(normalized_rows)
            combined = new_df if df.empty else pd.concat([df, new_df], ignore_index=True)
            self._save_atomic(combined)
            self._df = combined
            self._rebuild_cache()
            return assigned_ids

    def delete_by_video_id(self, video_id: str) -> int:
        """Delete all chunks belonging to `video_id` and persist atomically."""
        with self._lock:
            df = self.load()
            if df.empty or "video_id" not in df.columns:
                return 0
            before = len(df)
            filtered = df[df["video_id"] != video_id].reset_index(drop=True)
            removed = before - len(filtered)
            if removed > 0:
                self._save_atomic(filtered)
                self._df = filtered
                self._rebuild_cache()
            return removed

    def _save_atomic(self, df: pd.DataFrame) -> None:
        ensure_dir(self.embeddings_path.parent)
        tmp_path = self.embeddings_path.with_suffix(".joblib.tmp")
        try:
            joblib.dump(df, tmp_path)
            os.replace(tmp_path, self.embeddings_path)
        except Exception as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise EmbeddingError(f"Failed to persist embeddings to '{self.embeddings_path}': {exc}") from exc
