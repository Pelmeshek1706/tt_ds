from __future__ import annotations

from typing import Any

from langfuse import get_client


def current_trace_info() -> dict[str, str | None]:
    client = get_client()
    return {
        "trace_id": client.get_current_trace_id(),
        "trace_url": client.get_trace_url(),
    }


def update_current_span(*, metadata: dict[str, Any] | None = None, output: Any = None) -> None:
    client = get_client()
    client.update_current_span(metadata=metadata, output=output)
