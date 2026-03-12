from __future__ import annotations

from fastapi import APIRouter

from src.agent.agent_factory import get_agent_service
from src.eval.run_agent_eval import evaluate_agent
from src.retrieval.schemas import AgentRequest, AgentResponse

router = APIRouter(tags=["agent"])


@router.post("/search/agent", response_model=AgentResponse)
def search_agent(request: AgentRequest) -> AgentResponse:
    return get_agent_service().answer(request)


@router.post("/eval/agent")
def run_agent_eval() -> dict[str, object]:
    return evaluate_agent()
