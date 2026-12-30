"""Persistent local source catalog and upload storage for Papertrail."""

from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any


SOURCE_ID_RE = re.compile(r"^[a-f0-9]{64}$")


def catalog_path(database_root: Path) -> Path:
    return database_root / "workspace.json"


def load_sources(database_root: Path) -> list[dict[str, Any]]:
    try:
        contents = json.loads(catalog_path(database_root).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(contents, list):
        return []
    return [
        source
        for source in contents
        if isinstance(source, dict) and SOURCE_ID_RE.fullmatch(str(source.get("id", "")))
    ]


def save_sources(database_root: Path, sources: list[dict[str, Any]]) -> None:
    database_root.mkdir(parents=True, exist_ok=True)
    path = catalog_path(database_root)
    fd, temporary_name = tempfile.mkstemp(prefix=".workspace-", dir=database_root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(sources, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    finally:
        if os.path.exists(temporary_name):
            os.unlink(temporary_name)


def original_path(database_root: Path, source_id: str, suffix: str = "") -> Path:
    if not SOURCE_ID_RE.fullmatch(source_id):
        raise ValueError("Invalid source identifier.")
    originals = database_root / "originals"
    originals.mkdir(parents=True, exist_ok=True)
    clean_suffix = suffix.lower() if re.fullmatch(r"\.[a-z0-9]{1,10}", suffix.lower()) else ".bin"
    return originals / f"{source_id}{clean_suffix}"


def source_label(source: dict[str, Any]) -> str:
    return f"{source.get('name', 'Untitled source')} · {source.get('kind', 'Source')}"
