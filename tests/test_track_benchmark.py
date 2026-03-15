from __future__ import annotations

import json
from pathlib import Path

from src.eval.relevance_dataset import EvaluationQuery, QrelEntry
from src.eval.track_benchmark import benchmark_retrieval_modes, evaluate_article_query, evaluate_chunk_query
from src.retrieval.schemas import SearchHit, SearchRequest, SearchResponse


def _make_hit(
    *,
    doc_id: str,
    rank: int = 1,
    category_unclean: str | None = None,
    parent_doc_id: str | None = None,
    record_id: str | None = None,
) -> SearchHit:
    metadata = {}
    if record_id is not None:
        metadata["record_id"] = record_id
    return SearchHit(
        doc_id=doc_id,
        score=1.0 / rank,
        rank=rank,
        title=f"title-{doc_id}",
        summary="summary",
        snippet="snippet",
        category_unclean=category_unclean,
        parent_doc_id=parent_doc_id,
        metadata=metadata,
    )


def test_evaluate_article_query_metadata_track() -> None:
    query = EvaluationQuery(
        query_id="C_001",
        text="ekonomika 2021-09 inflace",
        query_type="metadata_aware",
        track="C",
        retrieval_level="article",
        filters={"category": "ekonomika"},
    )
    hits = [_make_hit(doc_id="a1", category_unclean="Ekonomika")]
    qrels = [QrelEntry(query_id="C_001", doc_id="a1", relevance=2, level="article")]

    metrics = evaluate_article_query(query, hits, qrels, top_k=10)

    assert metrics["Recall@10"] == 1.0
    assert metrics["FilterCompliance@10"] == 1.0


def test_evaluate_chunk_query_counts_support_docs() -> None:
    query = EvaluationQuery(
        query_id="D_001",
        text="compare",
        query_type="multi_hop",
        track="D",
        retrieval_level="chunk",
        gold_doc_ids=["a1", "a2"],
        gold_chunk_ids=["a1_chunk_0", "a2_chunk_0"],
    )
    hits = [
        _make_hit(doc_id="a1", parent_doc_id="a1", record_id="a1_chunk_0"),
        _make_hit(doc_id="a2", rank=2, parent_doc_id="a2", record_id="a2_chunk_0"),
    ]
    qrels = [
        QrelEntry(query_id="D_001", doc_id="a1_chunk_0", relevance=2, level="chunk", parent_id="a1"),
        QrelEntry(query_id="D_001", doc_id="a2_chunk_0", relevance=2, level="chunk", parent_id="a2"),
    ]

    metrics = evaluate_chunk_query(query, hits, qrels, top_k=10)

    assert metrics["ChunkRecall@10"] == 1.0
    assert metrics["SupportDocRecall@10"] == 1.0
    assert metrics["AllSupportDocsFound@10"] == 1.0


class _FakeRetrievalService:
    def search(self, request: SearchRequest) -> SearchResponse:
        hits = [_make_hit(doc_id="doc-1")] if request.mode in {"bm25", "dense"} else [_make_hit(doc_id="doc-x")]
        return SearchResponse(
            query=request.query,
            mode_requested=request.mode,
            mode_used=request.mode,
            total_hits=len(hits),
            took_ms=1.0,
            hits=hits,
        )


def test_benchmark_retrieval_modes_compares_methods(tmp_path: Path) -> None:
    queries_path = tmp_path / "queries.jsonl"
    qrels_path = tmp_path / "qrels.jsonl"

    queries_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "query_id": "q-1",
                        "text": "economy prague",
                        "query_type": "keyword",
                        "track": "A",
                        "retrieval_level": "article",
                        "mode": "auto",
                        "filters": {},
                        "gold_doc_ids": ["doc-1"],
                    }
                )
            ]
        ),
        encoding="utf-8",
    )
    qrels_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "query_id": "q-1",
                        "gold_doc_ids": ["doc-1"],
                        "supporting_doc_ids": ["doc-1"],
                        "graded_relevance": {"doc-1": 1.0},
                    }
                )
            ]
        ),
        encoding="utf-8",
    )

    results = benchmark_retrieval_modes(
        queries_path=queries_path,
        qrels_path=qrels_path,
        retrieval_service=_FakeRetrievalService(),
        modes=["bm25", "dense", "hybrid"],
        top_k=10,
    )

    assert results["bm25"]["overall"]["Recall@10"] == 1.0
    assert results["dense"]["overall"]["Recall@10"] == 1.0
    assert results["hybrid"]["overall"]["Recall@10"] == 0.0
