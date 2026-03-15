from __future__ import annotations

import pandas as pd

from src.common.settings import Settings, get_settings
from src.common.utils import chunk_words, join_text_fields, stable_hash


def build_chunks_frame(
    articles: pd.DataFrame,
    *,
    settings: Settings | None = None,
) -> pd.DataFrame:
    """Split article bodies into overlapping chunk records while preserving parent metadata."""

    settings = settings or get_settings()
    rows: list[dict[str, object]] = []

    for _, article in articles.iterrows():
        chunks = chunk_words(
            article["body"] or article["full_text"],
            size_words=settings.chunk_size_words,
            overlap_words=settings.chunk_overlap_words,
        )
        if not chunks:
            chunks = [article["full_text"]]

        for chunk_index, chunk_body in enumerate(chunks):
            chunk_id = stable_hash([str(article["doc_id"]), str(chunk_index)], prefix="chunk-")
            full_text = join_text_fields(article["title"], article["summary"], chunk_body)
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "parent_doc_id": article["doc_id"],
                    "doc_id": article["doc_id"],
                    "chunk_index": chunk_index,
                    "title": article["title"],
                    "summary": article["summary"],
                    "body": chunk_body,
                    "full_text": full_text,
                    "search_text": full_text,
                    "keywords": article["keywords"],
                    "category": article["category"],
                    "category_unclean": article["category_unclean"],
                    "date": article["date"],
                    "date_ts": article["date_ts"],
                    "url": article["url"],
                    "source_domain": article["source_domain"],
                    "server": article["server"],
                    "word_count": len(chunk_body.split()),
                    "unit": "chunk",
                }
            )

    return pd.DataFrame(rows)
