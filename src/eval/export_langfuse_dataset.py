from __future__ import annotations

from typing import Any

from src.common.settings import Settings, get_settings
from src.eval.build_qrels import load_jsonl
from src.observability.langfuse_setup import get_langfuse_client


def export_eval_dataset_to_langfuse(
    *,
    dataset_name: str = "czech-news-eval",
    settings: Settings | None = None,
) -> dict[str, Any]:
    settings = settings or get_settings()
    langfuse = get_langfuse_client(settings=settings)
    queries = load_jsonl(settings.eval_queries_path)
    qrels = {item["query_id"]: item for item in load_jsonl(settings.eval_qrels_path)}

    langfuse.create_dataset(
        name=dataset_name,
        description="Offline retrieval and agent evaluation set for Czech news search.",
    )

    created = 0
    for query in queries:
        qrel = qrels[query["query_id"]]
        langfuse.create_dataset_item(
            dataset_name=dataset_name,
            input=query,
            expected_output=qrel,
            metadata={"track": query["track"], "split": query["split"]},
            id=query["query_id"],
        )
        created += 1

    return {"dataset_name": dataset_name, "items_created": created}
