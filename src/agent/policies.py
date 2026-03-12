from __future__ import annotations

from dataclasses import dataclass

from langchain.agents.middleware.tool_call_limit import ToolCallLimitMiddleware

from src.common.settings import Settings, get_settings


@dataclass(slots=True)
class AgentPolicy:
    max_steps: int
    max_sources: int = 5


def build_agent_policy(*, settings: Settings | None = None) -> AgentPolicy:
    settings = settings or get_settings()
    return AgentPolicy(max_steps=settings.agent_max_steps)


def build_agent_middleware(*, settings: Settings | None = None) -> list[ToolCallLimitMiddleware]:
    settings = settings or get_settings()
    return [
        ToolCallLimitMiddleware(
            run_limit=settings.agent_max_steps,
            exit_behavior="end",
        )
    ]
