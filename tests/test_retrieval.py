from __future__ import annotations

from src.eval.metrics import mrr_at_k, ndcg_at_k, precision_at_k, recall_at_k
from src.retrieval.query_router import route_search_mode
from src.retrieval.schemas import SearchRequest


def test_query_router_prefers_keyword_for_explicit_terms() -> None:
    request = SearchRequest(query='"Citibank" OKD Ostrava', mode="auto")
    mode = route_search_mode(request)
    assert mode in {"keyword", "hybrid"}


def test_query_router_detects_multi_hop() -> None:
    request = SearchRequest(query="Porovnej Skodu vs Hyundai na ceskem trhu", mode="auto")
    assert route_search_mode(request) == "multi_hop"


def test_metrics_compute_expected_values() -> None:
    retrieved = ["d3", "d1", "d2"]
    gold = {"d1", "d2"}
    relevance = {"d1": 1.0, "d2": 1.0}

    assert recall_at_k(retrieved, gold, 2) == 0.5
    assert precision_at_k(retrieved, gold, 2) == 0.5
    assert mrr_at_k(retrieved, gold, 3) == 0.5
    assert 0.0 < ndcg_at_k(retrieved, relevance, 3) <= 1.0
