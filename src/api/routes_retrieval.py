from __future__ import annotations

from fastapi import APIRouter

from src.eval.run_retrieval_eval import evaluate_retrieval
from src.retrieval.retrievers import get_retrieval_service
from src.retrieval.schemas import SearchRequest, SearchResponse

router = APIRouter(tags=["retrieval"])


@router.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    return get_retrieval_service().search(request)


@router.post("/eval/retrieval")
def run_retrieval_eval() -> dict[str, object]:
    return evaluate_retrieval()
