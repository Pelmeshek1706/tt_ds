from __future__ import annotations

from datetime import date

from src.common.settings import Settings
from src.eval.metrics import mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from src.indexing.build_qdrant_index import build_payload_indexes
from src.retrieval.lexical import lexical_normalize, tokenize_for_bm25
from src.retrieval.query_router import route_search_mode
from src.retrieval.ranking import limit_hits_per_parent
from src.retrieval.retrievers import _build_filters
from src.retrieval.schemas import SearchHit, SearchRequest


def test_query_router_prefers_keyword_for_explicit_terms() -> None:
    request = SearchRequest(query='"Citibank" OKD Ostrava', mode="auto")
    mode = route_search_mode(request)
    assert mode == "bm25"


def test_query_router_prefers_bm25_for_short_keyword_queries() -> None:
    request = SearchRequest(query="citibank okd pohledavky", mode="auto")
    assert route_search_mode(request) == "bm25"


def test_query_router_detects_multi_hop() -> None:
    request = SearchRequest(query="Porovnej Skodu vs Hyundai na ceskem trhu", mode="auto")
    assert route_search_mode(request) == "multi_hop"


def test_query_router_prefers_hybrid_for_semantic_queries_when_sparse_enabled() -> None:
    request = SearchRequest(query="Ktera zprava vysvetluje rust inflace", mode="auto", query_type="semantic")
    settings = Settings(
        ENABLE_HYBRID=True,
        SPARSE_MODEL="opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1",
    )

    assert route_search_mode(request, settings=settings) == "hybrid"


def test_metrics_compute_expected_values() -> None:
    retrieved = ["d3", "d1", "d2"]
    gold = {"d1", "d2"}
    relevance = {"d1": 1.0, "d2": 1.0}

    assert recall_at_k(retrieved, gold, 2) == 0.5
    assert precision_at_k(retrieved, gold, 2) == 0.5
    assert mrr_at_k(retrieved, gold, 3) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevance, 3) <= 1.0


def test_lexical_normalization_and_tokenization() -> None:
    assert lexical_normalize("Praha, inflace!") == "praha inflace"
    assert tokenize_for_bm25("Český hokej slaví") == ["český", "hokej", "slaví"]


def test_limit_hits_per_parent_diversifies_chunk_results() -> None:
    hits = [
        SearchHit(doc_id="doc-1", parent_doc_id="doc-1", score=1.0, rank=1, title="a", summary="", snippet=""),
        SearchHit(doc_id="doc-1", parent_doc_id="doc-1", score=0.9, rank=2, title="b", summary="", snippet=""),
        SearchHit(doc_id="doc-2", parent_doc_id="doc-2", score=0.8, rank=3, title="c", summary="", snippet=""),
    ]

    limited = limit_hits_per_parent(hits, max_per_parent=1, top_k=10)

    assert [hit.parent_doc_id for hit in limited] == ["doc-1", "doc-2"]


def test_qdrant_payload_indexes_target_nested_meta_fields() -> None:
    field_names = {item["field_name"] for item in build_payload_indexes()}

    assert "meta.doc_id" in field_names
    assert "meta.category_unclean" in field_names
    assert "meta.date_ts" in field_names
    assert "meta.search_text" in field_names
    assert "meta.parent_doc_id" in field_names


def test_qdrant_filters_target_nested_meta_fields() -> None:
    request = SearchRequest(
        query='"Citibank" OKD',
        mode="dense",
        category="Ekonomika",
        keywords=["citibank"],
        parent_doc_ids=["doc-1"],
        date_from=date(2021, 9, 1),
        date_to=date(2021, 9, 30),
    )

    filters = _build_filters(request, search_text=request.query)
    keys = {condition.key for condition in filters.must}

    assert keys == {
        "meta.category_unclean",
        "meta.keywords",
        "meta.parent_doc_id",
        "meta.date_ts",
        "meta.search_text",
    }
