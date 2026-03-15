from __future__ import annotations

import numpy as np
import pandas as pd

from src.common.utils import parse_datetime
from src.data.build_chunks import build_chunks_frame
from src.data.build_documents import build_article_documents
from src.data.clean_dataset import clean_articles_frame


def test_clean_articles_frame_removes_leakage_and_builds_fields() -> None:
    frame = pd.DataFrame(
        [
            {
                "url": "https://example.com/a",
                "headline": "Titulek",
                "brief": "Shrnuti",
                "content": "Obsah clanku.",
                "keywords": ["Ekonomika", "Praha"],
                "category": 5,
                "category_unclean": "Ekonomika",
                "date": "2024-01-02T00:00:00Z",
                "server": 1,
                "authors": ["Autor"],
                "system_prompt": "leak",
                "user_prompt": "leak",
            }
        ]
    )

    cleaned = clean_articles_frame(frame)

    assert "system_prompt" not in cleaned.columns
    assert "user_prompt" not in cleaned.columns
    assert cleaned.loc[0, "title"] == "Titulek"
    assert cleaned.loc[0, "summary"] == "Shrnuti"
    assert cleaned.loc[0, "full_text"].startswith("Titulek")
    assert cleaned.loc[0, "doc_id"].startswith("doc-")


def test_build_chunks_frame_keeps_parent_reference() -> None:
    articles = pd.DataFrame(
        [
            {
                "doc_id": "doc-1",
                "title": "Titulek",
                "summary": "Shrnuti",
                "body": " ".join(["slovo"] * 500),
                "full_text": " ".join(["slovo"] * 500),
                "keywords": ["ekonomika"],
                "category": 5,
                "category_unclean": "Ekonomika",
                "date": "2024-01-02T00:00:00+00:00",
                "date_ts": 1704153600,
                "url": "https://example.com/a",
                "source_domain": "example.com",
                "server": 1,
            }
        ]
    )

    chunks = build_chunks_frame(articles)

    assert not chunks.empty
    assert chunks.loc[0, "parent_doc_id"] == "doc-1"
    assert chunks.loc[0, "chunk_id"].startswith("chunk-")


def test_build_article_documents_converts_numpy_metadata_to_jsonable() -> None:
    articles = pd.DataFrame(
        [
            {
                "doc_id": "doc-1",
                "full_text": "Obsah",
                "title": "Titulek",
                "summary": "Shrnuti",
                "category": np.int64(5),
                "category_unclean": "Ekonomika",
                "keywords": np.array(["ekonomika", "praha"]),
                "date": "2024-01-02T00:00:00+00:00",
                "date_ts": np.int64(1704153600),
                "url": "https://example.com/a",
                "source_domain": "example.com",
                "server": np.int64(1),
                "unit": "article",
                "search_text": "Obsah",
            }
        ]
    )

    documents = build_article_documents(articles)

    assert documents[0].meta["keywords"] == ["ekonomika", "praha"]
    assert documents[0].meta["category"] == 5


def test_parse_datetime_accepts_pandas_timestamp() -> None:
    parsed = parse_datetime(pd.Timestamp("2024-01-02"))

    assert parsed is not None
    assert parsed.isoformat().startswith("2024-01-02T00:00:00")
