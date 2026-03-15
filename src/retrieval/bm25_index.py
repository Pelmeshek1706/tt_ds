from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from datetime import date
from typing import Any

from haystack import Document

from src.retrieval.lexical import tokenize_for_bm25


@dataclass(slots=True)
class BM25Config:
    """Configuration for the in-memory BM25 lexical baseline."""

    title_weight: float = 2.5
    body_weight: float = 1.0
    k1: float = 1.5
    b: float = 0.75


def _clone_document(document: Document, *, score: float) -> Document:
    payload = document.to_dict(flatten=False)
    payload["score"] = score
    return Document.from_dict(payload)


def _matches_filters(document: Document, filters: dict[str, Any] | None) -> bool:
    if not filters:
        return True

    meta = document.meta or {}
    category = filters.get("category")
    if category is not None:
        category_candidates = {
            str(meta.get("category")).strip().lower() if meta.get("category") is not None else "",
            str(meta.get("category_unclean")).strip().lower() if meta.get("category_unclean") is not None else "",
        }
        if str(category).strip().lower() not in category_candidates:
            return False

    keywords = {str(item).strip().lower() for item in filters.get("keywords", []) if str(item).strip()}
    if keywords:
        document_keywords = {str(item).strip().lower() for item in (meta.get("keywords") or [])}
        if not document_keywords.intersection(keywords):
            return False

    parent_doc_ids = {str(item).strip() for item in filters.get("parent_doc_ids", []) if str(item).strip()}
    if parent_doc_ids:
        parent_id = str(meta.get("parent_doc_id") or meta.get("doc_id") or document.id)
        if parent_id not in parent_doc_ids:
            return False

    document_date = str(meta.get("date") or "")[:10]
    date_from = filters.get("date_from")
    if date_from is not None:
        expected = date_from.isoformat() if isinstance(date_from, date) else str(date_from)
        if not document_date or document_date < expected[:10]:
            return False

    date_to = filters.get("date_to")
    if date_to is not None:
        expected = date_to.isoformat() if isinstance(date_to, date) else str(date_to)
        if not document_date or document_date > expected[:10]:
            return False

    return True


class BM25Index:
    """Lightweight BM25 index over Haystack documents used for lexical baselines and filtering."""

    def __init__(self, documents: list[Document], config: BM25Config | None = None) -> None:
        self.documents = documents
        self.config = config or BM25Config()
        self.title_tokens = [tokenize_for_bm25(str(document.meta.get("title", ""))) for document in documents]
        self.body_tokens = [tokenize_for_bm25(document.content or "") for document in documents]
        self.title_tfs = [Counter(tokens) for tokens in self.title_tokens]
        self.body_tfs = [Counter(tokens) for tokens in self.body_tokens]
        self.title_dfs = self._document_frequencies(self.title_tfs)
        self.body_dfs = self._document_frequencies(self.body_tfs)
        self.title_lengths = [len(tokens) for tokens in self.title_tokens]
        self.body_lengths = [len(tokens) for tokens in self.body_tokens]
        self.avg_title_length = sum(self.title_lengths) / len(self.title_lengths) if documents else 0.0
        self.avg_body_length = sum(self.body_lengths) / len(self.body_lengths) if documents else 0.0

    @staticmethod
    def _document_frequencies(term_frequencies: list[Counter[str]]) -> dict[str, int]:
        dfs: dict[str, int] = {}
        for counter in term_frequencies:
            for token in counter:
                dfs[token] = dfs.get(token, 0) + 1
        return dfs

    def _idf(self, token: str, dfs: dict[str, int]) -> float:
        document_frequency = dfs.get(token, 0)
        if document_frequency == 0 or not self.documents:
            return 0.0
        numerator = len(self.documents) - document_frequency + 0.5
        denominator = document_frequency + 0.5
        return math.log(1 + (numerator / denominator))

    def _field_score(
        self,
        token: str,
        term_frequency: int,
        document_length: int,
        average_length: float,
        dfs: dict[str, int],
    ) -> float:
        if term_frequency == 0 or average_length == 0:
            return 0.0
        idf = self._idf(token, dfs)
        numerator = term_frequency * (self.config.k1 + 1)
        denominator = term_frequency + self.config.k1 * (
            1 - self.config.b + self.config.b * (document_length / average_length)
        )
        return idf * (numerator / denominator)

    def search(
        self,
        query_tokens: list[str],
        *,
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[Document]:
        """Score indexed documents with BM25 and return the best matching documents."""

        if not query_tokens:
            return []

        query_tf = Counter(query_tokens)
        hits: list[Document] = []
        for index, document in enumerate(self.documents):
            if not _matches_filters(document, filters):
                continue

            score = 0.0
            for token, count in query_tf.items():
                title_score = self._field_score(
                    token,
                    self.title_tfs[index].get(token, 0),
                    self.title_lengths[index],
                    self.avg_title_length,
                    self.title_dfs,
                )
                body_score = self._field_score(
                    token,
                    self.body_tfs[index].get(token, 0),
                    self.body_lengths[index],
                    self.avg_body_length,
                    self.body_dfs,
                )
                score += count * (
                    self.config.title_weight * title_score + self.config.body_weight * body_score
                )

            if score <= 0:
                continue
            hits.append(_clone_document(document, score=score))

        hits.sort(key=lambda item: float(item.score or 0.0), reverse=True)
        return hits[:top_k]
