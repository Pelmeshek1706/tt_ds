from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from datetime import UTC, date, datetime

from dateutil import parser

WHITESPACE_RE = re.compile(r"\s+")
TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def stable_hash(parts: Iterable[str | None], *, prefix: str = "") -> str:
    normalized = "||".join((part or "").strip().lower() for part in parts)
    digest = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
    return f"{prefix}{digest[:16]}"


def normalize_whitespace(value: str | None) -> str:
    if not value:
        return ""
    return WHITESPACE_RE.sub(" ", value).strip()


def ensure_list(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [normalize_whitespace(str(item)) for item in value if normalize_whitespace(str(item))]
    if isinstance(value, str):
        if not value.strip():
            return []
        if "," in value:
            parts = value.split(",")
            return [normalize_whitespace(part) for part in parts if normalize_whitespace(part)]
        return [normalize_whitespace(value)]
    return [normalize_whitespace(str(value))]


def join_text_fields(*parts: str | None) -> str:
    cleaned = [normalize_whitespace(part) for part in parts if normalize_whitespace(part)]
    return "\n\n".join(cleaned)


def parse_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day, tzinfo=UTC)
    elif hasattr(value, "to_pydatetime"):
        parsed = value.to_pydatetime()
    else:
        text = str(value).strip()
        if not text:
            return None
        try:
            parsed = parser.parse(text)
        except (ValueError, TypeError, OverflowError):
            return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def datetime_to_iso(value: datetime | None) -> str | None:
    return value.isoformat() if value else None


def datetime_to_timestamp(value: datetime | None) -> int | None:
    return int(value.timestamp()) if value else None


def chunk_words(text: str, *, size_words: int, overlap_words: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if size_words <= overlap_words:
        raise ValueError("size_words must be greater than overlap_words")

    chunks: list[str] = []
    start = 0
    step = size_words - overlap_words
    while start < len(words):
        piece = words[start : start + size_words]
        if not piece:
            break
        chunks.append(" ".join(piece))
        start += step
    return chunks


def tokenize_keywords(text: str | None) -> list[str]:
    if not text:
        return []
    return [token.lower() for token in TOKEN_RE.findall(text)]
