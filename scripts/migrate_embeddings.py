"""Validate and migrate legacy embeddings.joblib into data/embeddings/embeddings.joblib."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.repositories.embedding_repository import EmbeddingRepository


def migrate_embeddings(source: Path, destination: Path, expected_dim: int) -> None:
    """Load, validate, normalize, and write embeddings to the target path."""
    if not source.exists():
        raise FileNotFoundError(f"Source embeddings file not found: {source}")

    repo = EmbeddingRepository(source, expected_dimension=expected_dim)
    df = repo.load()
    if "video_id" not in df.columns:
        df["video_id"] = None

    dest_repo = EmbeddingRepository(destination, expected_dimension=expected_dim)
    dest_repo._save_atomic(df)
    print(f"Migrated and validated {len(df)} chunks (dim={repo.dimension()}) -> {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and migrate PyMentor embeddings.")
    parser.add_argument("--source", type=Path, default=Path("embeddings.joblib"))
    parser.add_argument("--destination", type=Path, default=Path("data/embeddings/embeddings.joblib"))
    parser.add_argument("--dim", type=int, default=1024)
    args = parser.parse_args()
    migrate_embeddings(args.source, args.destination, args.dim)


if __name__ == "__main__":
    main()
