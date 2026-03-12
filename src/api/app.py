from __future__ import annotations

from fastapi import FastAPI

from src.api.routes_agent import router as agent_router
from src.api.routes_retrieval import router as retrieval_router
from src.common.logging import setup_logging
from src.common.settings import get_settings
from src.observability.langfuse_setup import get_langfuse_client

settings = get_settings()
setup_logging(settings.log_level)
get_langfuse_client(settings=settings)

app = FastAPI(
    title="News Retrieval Agent",
    version="0.1.0",
    description="Retrieval-first Czech news search API built on Haystack, Qdrant, and LangChain.",
)

app.include_router(retrieval_router)
app.include_router(agent_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "environment": settings.app_env}
