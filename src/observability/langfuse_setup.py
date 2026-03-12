from __future__ import annotations

from langfuse import Langfuse

from src.common.settings import Settings, get_settings


def get_langfuse_client(*, settings: Settings | None = None) -> Langfuse:
    settings = settings or get_settings()
    return Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
        tracing_enabled=settings.langfuse_enabled,
        environment=settings.app_env,
    )
