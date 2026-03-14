from __future__ import annotations

import json
from functools import cached_property, lru_cache
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI

from src.agent.policies import build_agent_middleware, build_agent_policy
from src.agent.prompts import load_agent_system_prompt
from src.agent.tools import build_agent_tools
from src.common.settings import Settings, get_settings
from src.observability.tracing import annotate_current_run, current_trace_info, traceable_operation
from src.retrieval.retrievers import RetrievalService, get_retrieval_service
from src.retrieval.schemas import AgentRequest, AgentResponse, AgentToolCall, SearchHit


def _stringify_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if text:
                    parts.append(str(text))
            else:
                parts.append(str(item))
        return "\n".join(parts).strip()
    return str(content)


def _result_preview(content: str, *, limit: int = 280) -> str:
    compact = " ".join(content.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[: limit - 3]}..."


def _extract_hits_from_tool_payload(payload: str) -> list[SearchHit]:
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return []

    hits: list[SearchHit] = []
    for rank, item in enumerate(data.get("hits", []), start=1):
        hits.append(
            SearchHit(
                doc_id=item.get("doc_id", ""),
                score=0.0,
                rank=rank,
                title=item.get("title", ""),
                summary=item.get("summary", ""),
                snippet=item.get("snippet", ""),
                url=item.get("url"),
                category=item.get("category"),
                category_unclean=item.get("category"),
                date=item.get("date"),
            )
        )
    return hits


class AgentService:
    def __init__(
        self,
        *,
        settings: Settings | None = None,
        retrieval_service: RetrievalService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.retrieval_service = retrieval_service or get_retrieval_service()

    @cached_property
    def llm(self) -> ChatOpenAI:
        return ChatOpenAI(
            model=self.settings.agent_model,
            temperature=self.settings.agent_temperature,
            api_key=self.settings.lmstudio_api_key,
            base_url=self.settings.lmstudio_base_url,
            max_retries=1,
            use_responses_api=False,
        )

    @cached_property
    def agent(self):
        return create_agent(
            self.llm,
            tools=build_agent_tools(self.retrieval_service),
            system_prompt=load_agent_system_prompt(settings=self.settings),
            middleware=build_agent_middleware(settings=self.settings),
            name="czech-news-retrieval-agent",
        )

    def _fallback_response(self, request: AgentRequest, *, reason: str) -> AgentResponse:
        retrieval = self.retrieval_service.search_hybrid(request.query, top_k=request.top_k)
        if not retrieval.hits:
            retrieval = self.retrieval_service.search_keyword(request.query, top_k=request.top_k)

        answer = "Agent fallback: model call was skipped or failed."
        if retrieval.hits:
            citations = "\n".join(f"- [{hit.doc_id}] {hit.title} ({hit.url})" for hit in retrieval.hits[:3])
            answer = f"{answer}\n\nTop evidence:\n{citations}"

        return AgentResponse(
            query=request.query,
            answer=answer,
            sources=retrieval.hits[:5],
            debug={"fallback_reason": reason},
            trace_id=retrieval.trace_id,
            trace_url=retrieval.trace_url,
        )

    @traceable_operation(name="agent.answer", run_type="chain")
    def answer(self, request: AgentRequest) -> AgentResponse:
        policy = build_agent_policy(settings=self.settings)
        try:
            result = self.agent.invoke(
                {"messages": [{"role": "user", "content": request.query}]},
                config={"recursion_limit": max(policy.max_steps * 2, 8)},
            )
        except Exception as exc:  # pragma: no cover - exercised only with live LM Studio
            return self._fallback_response(request, reason=str(exc))

        messages = result["messages"]
        tool_records: list[AgentToolCall] = []
        tool_record_by_id: dict[str, AgentToolCall] = {}
        sources_by_doc_id: dict[str, SearchHit] = {}
        final_answer = ""

        for message in messages:
            if isinstance(message, AIMessage):
                final_answer = _stringify_message_content(message.content) or final_answer
                for tool_call in message.tool_calls:
                    record = AgentToolCall(
                        name=tool_call["name"],
                        arguments=tool_call.get("args", {}),
                    )
                    tool_records.append(record)
                    tool_record_by_id[tool_call["id"]] = record
            elif isinstance(message, ToolMessage):
                record = tool_record_by_id.get(message.tool_call_id)
                if record:
                    record.result_preview = _result_preview(_stringify_message_content(message.content))
                for hit in _extract_hits_from_tool_payload(_stringify_message_content(message.content)):
                    sources_by_doc_id.setdefault(hit.doc_id, hit)

        trace_info = current_trace_info()
        annotate_current_run(
            metadata={
                "tool_calls": [record.name for record in tool_records],
                "source_count": len(sources_by_doc_id),
            },
            outputs={
                "answer_preview": _result_preview(final_answer),
                "sources": list(sources_by_doc_id),
            },
        )

        response = AgentResponse(
            query=request.query,
            answer=final_answer or self._fallback_response(request, reason="empty_response").answer,
            sources=list(sources_by_doc_id.values())[:5],
            tool_calls=tool_records if request.return_steps else [],
            trace_id=trace_info["trace_id"],
            trace_url=trace_info["trace_url"],
        )
        annotate_current_run(
            metadata={"request": request.model_dump(mode="json")},
            outputs={"response": response.model_dump(mode="json")},
        )
        return response


@lru_cache(maxsize=1)
def get_agent_service() -> AgentService:
    return AgentService(settings=get_settings(), retrieval_service=get_retrieval_service())
