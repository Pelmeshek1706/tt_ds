from __future__ import annotations

from src.common.settings import Settings, get_settings


def experiment_tags(*, settings: Settings | None = None, extra: list[str] | None = None) -> list[str]:
    settings = settings or get_settings()
    tags = settings.langsmith_tags + [
        f"env:{settings.app_env}",
        f"embed:{settings.embedding_model}",
        f"reranker:{settings.reranker_model}",
        f"agent:{settings.agent_model}",
    ]
    if settings.enable_hybrid and settings.sparse_model:
        tags.append(f"sparse:{settings.sparse_model}")
    if extra:
        tags.extend(extra)
    return tags
