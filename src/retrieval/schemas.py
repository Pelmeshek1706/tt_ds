from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SearchMode = Literal["auto", "dense", "hybrid", "keyword", "chunk", "multi_hop"]


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: SearchMode = "auto"
    top_k: int | None = None
    rerank_top_k: int | None = None
    category: str | int | None = None
    keywords: list[str] = Field(default_factory=list)
    date_from: date | None = None
    date_to: date | None = None
    use_chunks: bool | None = None
    return_debug: bool = False

    @field_validator("keywords", mode="before")
    @classmethod
    def _normalize_keywords(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [part.strip() for part in value.split(",") if part.strip()]
        return [str(item).strip() for item in value if str(item).strip()]


class SearchHit(BaseModel):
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
    query: str = Field(min_length=1)
    top_k: int | None = None
    thread_id: str | None = None
    return_steps: bool = True


class AgentToolCall(BaseModel):
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_preview: str | None = None


class AgentResponse(BaseModel):
    query: str
    answer: str
    sources: list[SearchHit] = Field(default_factory=list)
    tool_calls: list[AgentToolCall] = Field(default_factory=list)
    trace_id: str | None = None
    trace_url: str | None = None
    debug: dict[str, Any] = Field(default_factory=dict)
