"""Abstract file storage interface with local and Azure Blob implementations."""

from __future__ import annotations

import logging
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import BinaryIO

from app.core.exceptions import StorageError
from app.core.security import safe_resolve_path
from app.utils.file_utils import ensure_dir, stream_save_file

logger = logging.getLogger(__name__)


class StorageBackend(ABC):
    """Storage abstraction enabling seamless swap from local disk to Azure Blob Storage."""

    @abstractmethod
    def save_stream(self, stream: BinaryIO, key: str) -> tuple[int, str]:
        """Persist a binary stream under `key` and return (size_bytes, sha256_hex)."""

    @abstractmethod
    def save_bytes(self, content: bytes, key: str) -> None:
        """Persist raw bytes under `key`."""

    @abstractmethod
    def read_bytes(self, key: str) -> bytes:
        """Read raw bytes stored at `key`."""

    @abstractmethod
    def get_local_path(self, key: str) -> Path:
        """Return a local filesystem path for tools like FFmpeg/Whisper."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Return True if `key` exists in storage."""

    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete `key` if it exists."""


class LocalStorageBackend(StorageBackend):
    """Local filesystem storage backend with path-traversal protection."""

    def __init__(self, base_dir: Path) -> None:
        self.base_dir = ensure_dir(Path(base_dir).resolve())

    def _resolve(self, key: str) -> Path:
        return safe_resolve_path(self.base_dir, key)

    def save_stream(self, stream: BinaryIO, key: str) -> tuple[int, str]:
        target = self._resolve(key)
        try:
            return stream_save_file(stream, target)
        except OSError as exc:
            raise StorageError(f"Failed to save file '{key}': {exc}") from exc

    def save_bytes(self, content: bytes, key: str) -> None:
        target = self._resolve(key)
        try:
            ensure_dir(target.parent)
            target.write_bytes(content)
        except OSError as exc:
            raise StorageError(f"Failed to write bytes to '{key}': {exc}") from exc

    def read_bytes(self, key: str) -> bytes:
        target = self._resolve(key)
        try:
            return target.read_bytes()
        except OSError as exc:
            raise StorageError(f"Failed to read '{key}': {exc}") from exc

    def get_local_path(self, key: str) -> Path:
        return self._resolve(key)

    def exists(self, key: str) -> bool:
        return self._resolve(key).exists()

    def delete(self, key: str) -> None:
        target = self._resolve(key)
        try:
            if target.exists():
                target.unlink()
        except OSError as exc:
            raise StorageError(f"Failed to delete '{key}': {exc}") from exc


class AzureBlobStorageBackend(StorageBackend):
    """Azure Blob Storage backend authenticated via Managed Identity (DefaultAzureCredential)."""

    def __init__(self, account_url: str, container_name: str, scratch_dir: Path) -> None:
        if not account_url:
            raise StorageError("AZURE_STORAGE_ACCOUNT_URL must be set for azure_blob backend.")
        try:
            from azure.core.exceptions import AzureError
            from azure.identity import DefaultAzureCredential
            from azure.storage.blob import BlobServiceClient
        except ImportError as exc:
            raise StorageError(
                "Azure storage dependencies missing. Install 'azure-storage-blob' and 'azure-identity'."
            ) from exc

        self._azure_error_cls = AzureError
        self.scratch_dir = ensure_dir(Path(scratch_dir).resolve())
        credential = DefaultAzureCredential()
        self._service_client = BlobServiceClient(account_url=account_url, credential=credential)
        self._container_client = self._service_client.get_container_client(container_name)
        try:
            if not self._container_client.exists():
                self._container_client.create_container()
        except (self._azure_error_cls, OSError) as exc:
            logger.warning("Could not verify/create Azure container '%s': %s", container_name, exc)

    def save_stream(self, stream: BinaryIO, key: str) -> tuple[int, str]:
        with tempfile.NamedTemporaryFile(dir=self.scratch_dir, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            size_bytes, sha256 = stream_save_file(stream, tmp_path)
            blob_client = self._container_client.get_blob_client(key)
            with open(tmp_path, "rb") as data:
                blob_client.upload_blob(data, overwrite=True)
            return size_bytes, sha256
        except Exception as exc:
            raise StorageError(f"Failed to upload '{key}' to Azure Blob Storage: {exc}") from exc
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    def save_bytes(self, content: bytes, key: str) -> None:
        try:
            self._container_client.get_blob_client(key).upload_blob(content, overwrite=True)
        except Exception as exc:
            raise StorageError(f"Failed to upload bytes '{key}' to Azure Blob: {exc}") from exc

    def read_bytes(self, key: str) -> bytes:
        try:
            return self._container_client.get_blob_client(key).download_blob().readall()
        except Exception as exc:
            raise StorageError(f"Failed to download '{key}' from Azure Blob: {exc}") from exc

    def get_local_path(self, key: str) -> Path:
        local_cache = safe_resolve_path(self.scratch_dir, key)
        if not local_cache.exists():
            ensure_dir(local_cache.parent)
            local_cache.write_bytes(self.read_bytes(key))
        return local_cache

    def exists(self, key: str) -> bool:
        return self._container_client.get_blob_client(key).exists()

    def delete(self, key: str) -> None:
        try:
            self._container_client.get_blob_client(key).delete_blob()
        except (self._azure_error_cls, OSError) as exc:
            logger.warning("Azure Blob delete failed for '%s': %s", key, exc)
