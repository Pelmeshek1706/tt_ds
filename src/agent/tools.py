from __future__ import annotations

import json
from typing import Any

from langchain.tools import tool

from src.observability.tracing import traceable_operation
from src.retrieval.retrievers import RetrievalService
from src.retrieval.schemas import SearchHit


def _compact_hits(hits: list[SearchHit], *, limit: int = 5) -> list[dict[str, Any]]:
    return [
        {
            "doc_id": hit.doc_id,
            "title": hit.title,
            "summary": hit.summary,
            "snippet": hit.snippet,
            "url": hit.url,
            "date": hit.date,
            "category": hit.category_unclean or hit.category,
        }
        for hit in hits[:limit]
    ]


def build_agent_tools(retrieval_service: RetrievalService) -> list[Any]:
    @tool
    @traceable_operation(name="agent.tool.search_keyword", run_type="tool")
    def search_keyword(query: str, top_k: int = 5) -> str:
        """Run keyword-oriented retrieval for explicit lexical queries."""
        response = retrieval_service.search_keyword(query, top_k=top_k)
        return json.dumps(
            {
                "mode": response.mode_used,
                "hits": _compact_hits(response.hits, limit=top_k),
                "trace_id": response.trace_id,
            },
            ensure_ascii=False,
        )

    @tool
    @traceable_operation(name="agent.tool.search_hybrid", run_type="tool")
    def search_hybrid(query: str, top_k: int = 5) -> str:
        """Run hybrid retrieval for semantic or broad questions."""
        response = retrieval_service.search_hybrid(query, top_k=top_k)
        return json.dumps(
            {
                "mode": response.mode_used,
                "hits": _compact_hits(response.hits, limit=top_k),
                "trace_id": response.trace_id,
            },
            ensure_ascii=False,
        )

    @tool
    @traceable_operation(name="agent.tool.search_with_filters", run_type="tool")
    def search_with_filters(
        query: str,
        category: str | int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        top_k: int = 5,
    ) -> str:
        """Run retrieval with explicit category and date filters."""
        response = retrieval_service.search_with_filters(
            query=query,
            category=category,
            date_from=date_from,
            date_to=date_to,
            top_k=top_k,
        )
        return json.dumps(
            {
                "mode": response.mode_used,
                "hits": _compact_hits(response.hits, limit=top_k),
                "trace_id": response.trace_id,
            },
            ensure_ascii=False,
        )

    @tool
    @traceable_operation(name="agent.tool.search_multi_hop", run_type="tool")
    def search_multi_hop(query: str, top_k: int = 5) -> str:
        """Run multi-hop retrieval across multiple subqueries and rerank the union."""
        response = retrieval_service.search_multi_hop(query, top_k=top_k)
        return json.dumps(
            {
                "mode": response.mode_used,
                "hits": _compact_hits(response.hits, limit=top_k),
                "trace_id": response.trace_id,
            },
            ensure_ascii=False,
        )

    @tool
    @traceable_operation(name="agent.tool.rerank_and_answer", run_type="tool")
    def rerank_and_answer(query: str, candidate_ids: list[str], top_k: int = 3) -> str:
        """Fetch candidate documents by id, rerank them for the query, and return an evidence pack."""
        response = retrieval_service.rerank_by_doc_ids(query=query, doc_ids=candidate_ids, top_k=top_k)
        hit_lines = [f"[{hit.doc_id}] {hit.title} ({hit.url})" for hit in response.hits[:top_k]]
        return json.dumps(
            {
                "mode": "rerank_only",
                "hits": _compact_hits(response.hits, limit=top_k),
                "answer_hint": "\n".join(hit_lines),
                "trace_id": response.trace_id,
            },
            ensure_ascii=False,
        )

    return [
        search_keyword,
        search_hybrid,
        search_with_filters,
        search_multi_hop,
        rerank_and_answer,
    ]
