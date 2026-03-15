from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SearchMode = Literal["auto", "bm25", "dense", "hybrid", "keyword", "chunk", "multi_hop"]


class SearchRequest(BaseModel):
    """Validated search request shared by API, benchmark, and agent tools."""

    query: str = Field(min_length=1)
    mode: SearchMode = "auto"
    top_k: int | None = None
    rerank_top_k: int | None = None
    candidate_top_k: int | None = None
    category: str | int | None = None
    keywords: list[str] = Field(default_factory=list)
    parent_doc_ids: list[str] = Field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None
    use_chunks: bool | None = None
    query_type: str | None = None
    max_hits_per_parent: int | None = None
    return_debug: bool = False

    @field_validator("keywords", mode="before")
    @classmethod
    def _normalize_keywords(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return [str(item).strip() for item in value if str(item).strip()]

    @field_validator("parent_doc_ids", mode="before")
    @classmethod
    def _normalize_parent_doc_ids(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return [str(item).strip() for item in value if str(item).strip()]


class SearchHit(BaseModel):
    """Serializable ranked hit returned by the retrieval layer."""

    doc_id: str
    score: float
    rank: int
    title: str
    summary: str
    snippet: str
    url: str | None = None
    category: str | int | None = None
    category_unclean: str | None = None
    date: str | None = None
    parent_doc_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchResponse(BaseModel):
    """Top-level retrieval response returned by the service and API."""

    query: str
    mode_requested: SearchMode
    mode_used: SearchMode
    total_hits: int
    took_ms: float
    hits: list[SearchHit]
    trace_id: str | None = None
    trace_url: str | None = None
    debug: dict[str, Any] = Field(default_factory=dict)


class AgentRequest(BaseModel):
    """Validated request payload for the retrieval agent."""

    query: str = Field(min_length=1)
    top_k: int | None = None
    thread_id: str | None = None
    return_steps: bool = True


class AgentToolCall(BaseModel):
    """Structured trace of an individual tool invocation made by the agent."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_preview: str | None = None


class AgentResponse(BaseModel):
    """Agent answer enriched with sources, tool calls, and trace metadata."""

    query: str
    answer: str
    sources: list[SearchHit] = Field(default_factory=list)
    tool_calls: list[AgentToolCall] = Field(default_factory=list)
    trace_id: str | None = None
    trace_url: str | None = None
    debug: dict[str, Any] = Field(default_factory=dict)
