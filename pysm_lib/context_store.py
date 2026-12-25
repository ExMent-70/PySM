"""Storage backends for PySM runtime context."""

from __future__ import annotations

import json
import os
import pathlib
import uuid
from typing import Any, Dict


class ContextStoreError(RuntimeError):
    """Base error for context storage failures."""


class FileContextStore:
    """Compatibility context store backed by the existing JSON file."""

    backend_name = "file"

    def __init__(self, path: pathlib.Path):
        self.path = path

    @property
    def generation(self) -> int:
        try:
            return int(self.path.stat().st_mtime_ns)
        except OSError:
            return 0

    def load(self) -> Dict[str, Any]:
        if not self.path.is_file():
            return {}
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}

    def transaction_lock(self):
        """Serialize cooperating Windows writers for a single canonical path."""
        from .context_shared_memory import _named_mutex

        key = uuid.uuid5(uuid.NAMESPACE_URL, os.path.normcase(str(self.path.resolve())))
        return _named_mutex(f"Local\\PySM_File_{key.hex}")

    def load_strict(self) -> Dict[str, Any]:
        """Never replace an unreadable context with an empty dictionary."""
        with self.path.open(encoding="utf-8-sig") as stream:
            data = json.load(stream)
        if not isinstance(data, dict):
            raise ContextStoreError("Файл контекста должен содержать объект JSON.")
        return data

    def save(self, data: Dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_name(f"{self.path.name}.{os.getpid()}.{id(data)}.tmp")
        with self.transaction_lock():
            try:
                with open(temp_path, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
                os.replace(temp_path, self.path)
            finally:
                temp_path.unlink(missing_ok=True)

    def close(self) -> None:
        return None

    def unlink(self) -> None:
        return None
