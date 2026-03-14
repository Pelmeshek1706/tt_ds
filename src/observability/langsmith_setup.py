from __future__ import annotations

from functools import lru_cache

from langsmith import Client

from src.common.settings import get_settings


@lru_cache(maxsize=1)
def get_langsmith_client() -> Client:
    settings = get_settings()
    kwargs: dict[str, object] = {}
    if settings.langsmith_endpoint:
        kwargs["api_url"] = settings.langsmith_endpoint
    if settings.langsmith_api_key:
        kwargs["api_key"] = settings.langsmith_api_key
    if settings.langsmith_workspace_id:
        kwargs["workspace_id"] = settings.langsmith_workspace_id
    return Client(**kwargs)
