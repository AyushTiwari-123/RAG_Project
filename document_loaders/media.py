"""Media analysis adapters used during ingestion."""

from __future__ import annotations

from pathlib import Path

from gemini_llm import analyze_media_with_gemini


MIME_TYPES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".pdf": "application/pdf",
}


def analyze_media(content: bytes, filename: str, kind: str, *, api_key: str | None = None) -> dict:
    """Analyze supported media and return searchable text plus suggested questions."""
    mime_type = MIME_TYPES.get(Path(filename).suffix.lower())
    if not mime_type:
        raise ValueError(f"Unsupported media format: {Path(filename).suffix}")
    return analyze_media_with_gemini(content, mime_type, kind, filename, api_key=api_key)
