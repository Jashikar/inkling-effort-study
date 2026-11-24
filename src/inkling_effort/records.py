"""Work keys, prompt hashing and append-only JSONL storage.

The record format is documented in docs/design.md. Rule: files under runs/
are only ever appended to, never edited.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import warnings
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


@dataclass(frozen=True)
class WorkKey:
    """One unit of work. A key is either done (has an ok record) or not."""

    benchmark: str
    item_id: str
    effort: str
    sample_idx: int

    def as_str(self) -> str:
        """Return the canonical string form used in records and lookups."""
        return f"{self.benchmark}|{self.item_id}|{self.effort}|{self.sample_idx}"


@dataclass(frozen=True)
class WorkItem:
    """A work key plus the exact frozen prompt to send."""

    key: WorkKey
    messages: list[dict[str, str]]
    prompt_hash: str


def prompt_hash(messages: list[dict[str, str]]) -> str:
    """Hash a message list canonically, so identical prompts get identical hashes."""
    canonical = json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def file_sha256(path: Path) -> str:
    """Return the sha256 of a file's bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


class JsonlAppender:
    """Thread-safe, crash-tolerant appender: one JSON object per line, fsynced."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)
        self._repair_trailing_newline()

    def _repair_trailing_newline(self) -> None:
        """If a crash left a partial last line, start the next record on a fresh line."""
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with self.path.open("rb") as handle:
            handle.seek(-1, os.SEEK_END)
            last_byte = handle.read(1)
        if last_byte != b"\n":
            with self.path.open("ab") as handle:
                handle.write(b"\n")

    def append(self, record: dict[str, Any]) -> None:
        """Write one record and flush it to disk before returning."""
        line = json.dumps(record, ensure_ascii=False) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield records from a JSONL file, skipping (and warning about) corrupt lines."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                warnings.warn(f"{path}:{line_no}: skipping corrupt line", stacklevel=2)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    """Write records to a fresh JSONL file (used for frozen data, not for runs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")


def completed_keys(attempts_path: Path) -> set[str]:
    """Return keys that already have a successful attempt. These are never re-sent."""
    return {r["key"] for r in read_jsonl(attempts_path) if r.get("status") == "ok"}
