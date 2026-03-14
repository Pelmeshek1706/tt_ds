from __future__ import annotations

from langsmith.utils import LangSmithConflictError

from src.common.settings import Settings, get_settings
from src.eval.build_qrels import load_jsonl
from src.observability.langsmith_setup import get_langsmith_client


def export_eval_dataset_to_langsmith(
    *,
    dataset_name: str = "czech-news-eval",
    settings: Settings | None = None,
) -> dict[str, object]:
    settings = settings or get_settings()
    client = get_langsmith_client()
    queries = load_jsonl(settings.eval_queries_path)
    qrels = {item["query_id"]: item for item in load_jsonl(settings.eval_qrels_path)}

    try:
        dataset = client.create_dataset(
            dataset_name=dataset_name,
            description="Offline retrieval and agent evaluation set for Czech news search.",
            metadata={"project": settings.langsmith_project},
        )
    except LangSmithConflictError:
        dataset = next(client.list_datasets(dataset_name=dataset_name))

    examples = [
        {
            "inputs": query,
            "outputs": qrels[query["query_id"]],
            "metadata": {"track": query["track"]},
            "split": [query["split"]],
            "example_id": query["query_id"],
        }
        for query in queries
    ]
    client.create_examples(dataset_id=dataset.id, examples=examples)

    return {"dataset_name": dataset_name, "dataset_id": str(dataset.id), "items_created": len(examples)}
