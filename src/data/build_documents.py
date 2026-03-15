from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from haystack import Document
from numpy import generic, ndarray

ARTICLE_META_FIELDS = [
    "doc_id",
    "title",
    "summary",
    "category",
    "category_unclean",
    "keywords",
    "date",
    "date_ts",
    "url",
    "source_domain",
    "server",
    "unit",
    "search_text",
]

CHUNK_META_FIELDS = ARTICLE_META_FIELDS + [
    "parent_doc_id",
    "chunk_id",
    "chunk_index",
]


def _row_to_meta(row: pd.Series, fields: Iterable[str]) -> dict[str, object]:
    def to_jsonable(value: object) -> object:
        if isinstance(value, dict):
            return {str(key): to_jsonable(item) for key, item in value.items()}
        if isinstance(value, ndarray):
            return [to_jsonable(item) for item in value.tolist()]
        if isinstance(value, generic):
            return value.item()
        if isinstance(value, (list, tuple, set)):
            return [to_jsonable(item) for item in value]
        return value

    meta: dict[str, object] = {}
    for field in fields:
        value = row.get(field)
        if pd.isna(value) if not isinstance(value, (list, tuple, set, ndarray, dict)) else False:
            continue
        meta[field] = to_jsonable(value)
    return meta


def build_article_documents(dataframe: pd.DataFrame) -> list[Document]:
    """Convert normalized article rows into Haystack documents for article retrieval."""

    documents: list[Document] = []
    for _, row in dataframe.iterrows():
        documents.append(
            Document(
                id=row["doc_id"],
                content=row["full_text"],
                meta=_row_to_meta(row, ARTICLE_META_FIELDS),
            )
        )
    return documents


def build_chunk_documents(dataframe: pd.DataFrame) -> list[Document]:
    """Convert chunk rows into Haystack documents for evidence-level retrieval."""

    documents: list[Document] = []
    for _, row in dataframe.iterrows():
        documents.append(
            Document(
                id=row["chunk_id"],
                content=row["full_text"],
                meta=_row_to_meta(row, CHUNK_META_FIELDS),
            )
        )
    return documents
