from __future__ import annotations

from collections import defaultdict

from haystack import Document

from src.retrieval.schemas import SearchHit


def parent_key_for_document(document: Document) -> str:
    """Return the parent article identifier for a document or chunk."""

    meta = document.meta or {}
    return str(meta.get("parent_doc_id") or meta.get("doc_id") or document.id)


def parent_key_for_hit(hit: SearchHit) -> str:
    """Return the parent article identifier for an API search hit."""

    return hit.parent_doc_id or hit.doc_id


def limit_documents_per_parent(
    documents: list[Document],
    *,
    max_per_parent: int | None = None,
    top_k: int | None = None,
) -> list[Document]:
    """Cap the number of retrieved documents per parent article to increase diversity."""

    if max_per_parent is None or max_per_parent <= 0:
        return documents[:top_k] if top_k is not None else list(documents)

    parent_counts: dict[str, int] = defaultdict(int)
    limited: list[Document] = []
    for document in documents:
        parent_key = parent_key_for_document(document)
        if parent_counts[parent_key] >= max_per_parent:
            continue
        parent_counts[parent_key] += 1
        limited.append(document)
        if top_k is not None and len(limited) >= top_k:
            break
    return limited


def limit_hits_per_parent(
    hits: list[SearchHit],
    *,
    max_per_parent: int | None = None,
    top_k: int | None = None,
) -> list[SearchHit]:
    """Apply parent-level diversification to serialized search hits."""

    if max_per_parent is None or max_per_parent <= 0:
        return hits[:top_k] if top_k is not None else list(hits)

    parent_counts: dict[str, int] = defaultdict(int)
    limited: list[SearchHit] = []
    for hit in hits:
        parent_key = parent_key_for_hit(hit)
        if parent_counts[parent_key] >= max_per_parent:
            continue
        parent_counts[parent_key] += 1
        limited.append(hit)
        if top_k is not None and len(limited) >= top_k:
            break
    return limited
