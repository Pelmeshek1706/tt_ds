from __future__ import annotations

from contextlib import contextmanager
from typing import Any

from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree, tracing_context

from src.common.settings import get_settings
from src.observability.langsmith_setup import get_langsmith_client


def current_trace_info() -> dict[str, str | None]:
    run_tree = get_current_run_tree()
    return {
        "trace_id": str(run_tree.trace_id or run_tree.id) if run_tree else None,
        "trace_url": run_tree.get_url() if run_tree else None,
    }


def annotate_current_run(
    *,
    metadata: dict[str, Any] | None = None,
    outputs: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> None:
    run_tree = get_current_run_tree()
    if run_tree is None:
        return
    if metadata:
        run_tree.add_metadata(metadata)
    if outputs:
        run_tree.add_outputs(outputs)
    if tags:
        run_tree.add_tags(tags)


def traceable_operation(*, name: str, run_type: str):
    settings = get_settings()
    return traceable(
        run_type=run_type,
        name=name,
        project_name=settings.langsmith_project,
        tags=settings.langsmith_tags or None,
        client=get_langsmith_client(),
        enabled=settings.langsmith_tracing,
    )


@contextmanager
def langsmith_context(*, metadata: dict[str, Any] | None = None, tags: list[str] | None = None):
    settings = get_settings()
    merged_tags = settings.langsmith_tags + (tags or [])
    with tracing_context(
        project_name=settings.langsmith_project,
        tags=merged_tags or None,
        metadata=metadata,
        enabled=settings.langsmith_tracing,
        client=get_langsmith_client(),
    ):
        yield
