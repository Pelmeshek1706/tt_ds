from __future__ import annotations

import json

from src.agent.tools import build_agent_tools
from src.retrieval.schemas import SearchHit, SearchResponse


class FakeRetrievalService:
    def _response(self) -> SearchResponse:
        return SearchResponse(
            query="q",
            mode_requested="dense",
            mode_used="dense",
            total_hits=1,
            took_ms=1.0,
            hits=[
                SearchHit(
                    doc_id="doc-1",
                    score=0.9,
                    rank=1,
                    title="Titulek",
                    summary="Shrnuti",
                    snippet="Snippet",
                    url="https://example.com",
                )
            ],
        )

    def search_keyword(self, query: str, *, top_k: int | None = None) -> SearchResponse:
        return self._response()

    def search_hybrid(self, query: str, *, top_k: int | None = None) -> SearchResponse:
        return self._response()

    def search_with_filters(self, **_: object) -> SearchResponse:
        return self._response()

    def search_multi_hop(self, query: str, *, top_k: int | None = None) -> SearchResponse:
        return self._response()

    def rerank_by_doc_ids(self, *, query: str, doc_ids: list[str], top_k: int | None = None) -> SearchResponse:
        return self._response()


def test_agent_tools_return_json_payload() -> None:
    tools = {tool.name: tool for tool in build_agent_tools(FakeRetrievalService())}
    payload = tools["search_keyword"].invoke({"query": "dotaz", "top_k": 1})
    data = json.loads(payload)

    assert data["hits"][0]["doc_id"] == "doc-1"
