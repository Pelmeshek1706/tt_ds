from __future__ import annotations

import re
import unicodedata

PUNCTUATION_PATTERN = re.compile(r"[^\w\s]", flags=re.UNICODE)
WHITESPACE_PATTERN = re.compile(r"\s+")


def normalize_text(text: str, *, lowercase: bool = True) -> str:
    normalized = unicodedata.normalize("NFKC", text or "")
    normalized = normalized.replace("\u00A0", " ")
    if lowercase:
        normalized = normalized.lower()
    normalized = WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()


def lexical_normalize(text: str) -> str:
    normalized = normalize_text(text)
    normalized = PUNCTUATION_PATTERN.sub(" ", normalized)
    normalized = normalized.replace("_", " ")
    normalized = WHITESPACE_PATTERN.sub(" ", normalized)
    return normalized.strip()


def tokenize_for_bm25(text: str) -> list[str]:
    if not text:
        return []
    return [token for token in lexical_normalize(text).split(" ") if token]
