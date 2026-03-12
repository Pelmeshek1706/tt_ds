from __future__ import annotations

from collections.abc import Iterable

import pandas as pd
from haystack import Document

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
    meta: dict[str, object] = {}
    for field in fields:
        value = row.get(field)
        if pd.isna(value) if not isinstance(value, list) else False:
            continue
        meta[field] = value
    return meta


def build_article_documents(dataframe: pd.DataFrame) -> list[Document]:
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
