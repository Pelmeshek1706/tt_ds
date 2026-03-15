from __future__ import annotations

from haystack import Document

from src.retrieval.bm25_index import BM25Index


def test_bm25_prefers_title_match() -> None:
    documents = [
        Document(
            id="doc-1",
            content="Praha ekonomika inflace",
            meta={"doc_id": "doc-1", "title": "Ekonomika v Praze", "category_unclean": "Ekonomika"},
        ),
        Document(
            id="doc-2",
            content="Český hokej slaví velké vítězství",
            meta={"doc_id": "doc-2", "title": "Hokej slaví", "category_unclean": "Sport"},
        ),
    ]

    index = BM25Index(documents)
    hits = index.search(["hokej"], top_k=2)

    assert hits[0].meta["doc_id"] == "doc-2"


def test_bm25_supports_metadata_filters() -> None:
    documents = [
        Document(
            id="doc-1",
            content="Praha ekonomika inflace",
            meta={
                "doc_id": "doc-1",
                "title": "Ekonomika v Praze",
                "category_unclean": "Ekonomika",
                "keywords": ["praha"],
                "date": "2024-01-02T00:00:00+00:00",
            },
        ),
        Document(
            id="doc-2",
            content="Praha sport hokej",
            meta={
                "doc_id": "doc-2",
                "title": "Sport v Praze",
                "category_unclean": "Sport",
                "keywords": ["praha"],
                "date": "2024-01-02T00:00:00+00:00",
            },
        ),
    ]

    index = BM25Index(documents)
    hits = index.search(["praha"], top_k=5, filters={"category": "Ekonomika"})

    assert len(hits) == 1
    assert hits[0].meta["doc_id"] == "doc-1"
