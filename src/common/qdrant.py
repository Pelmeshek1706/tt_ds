from __future__ import annotations


def meta_payload_field(field_name: str) -> str:
    """Return the Qdrant payload path for Haystack document metadata fields."""

    return f"meta.{field_name}"
