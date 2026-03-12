from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import routes_agent, routes_retrieval
from src.api.app import app
from src.retrieval.schemas import AgentResponse, SearchHit, SearchResponse


class FakeRetrievalService:
    def search(self, request):  # type: ignore[no-untyped-def]
        return SearchResponse(
            query=request.query,
            mode_requested=request.mode,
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


class FakeAgentService:
    def answer(self, request):  # type: ignore[no-untyped-def]
        return AgentResponse(query=request.query, answer="hotovo")


def test_health_endpoint() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_search_endpoint(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(routes_retrieval, "get_retrieval_service", lambda: FakeRetrievalService())
    client = TestClient(app)
    response = client.post("/search", json={"query": "dotaz"})

    assert response.status_code == 200
    assert response.json()["hits"][0]["doc_id"] == "doc-1"


def test_agent_endpoint(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.setattr(routes_agent, "get_agent_service", lambda: FakeAgentService())
    client = TestClient(app)
    response = client.post("/search/agent", json={"query": "dotaz"})

    assert response.status_code == 200
    assert response.json()["answer"] == "hotovo"
