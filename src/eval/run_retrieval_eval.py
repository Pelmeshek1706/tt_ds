from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.settings import Settings, get_settings
from src.eval.build_qrels import load_jsonl
from src.eval.metrics import (
    metrics_by_track,
    mrr_at_k,
    multi_hit_recall,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    summarize_metrics,
)
from src.retrieval.retrievers import RetrievalService, get_retrieval_service
from src.retrieval.schemas import SearchRequest


def evaluate_retrieval(
    *,
    settings: Settings | None = None,
    retrieval_service: RetrievalService | None = None,
) -> dict[str, Any]:
    """Run the legacy retrieval evaluation loop over the generated benchmark queries."""

    settings = settings or get_settings()
    retrieval_service = retrieval_service or get_retrieval_service()
    queries = load_jsonl(settings.eval_queries_path)
    qrels = {item["query_id"]: item for item in load_jsonl(settings.eval_qrels_path)}

    per_query: list[dict[str, Any]] = []
    for query in queries:
        qrel = qrels[query["query_id"]]
        response = retrieval_service.search(
            SearchRequest(
                query=query["query"],
                mode=query.get("mode", "auto"),
                category=query.get("category"),
                query_type=query.get("query_type"),
                date_from=query.get("date_from"),
                date_to=query.get("date_to"),
                use_chunks=query.get("retrieval_level") == "chunk",
                top_k=settings.top_k_retrieval,
            )
        )
        retrieved_doc_ids = [hit.doc_id for hit in response.hits]
        gold = set(qrel["gold_doc_ids"])
        supporting = set(qrel.get("supporting_doc_ids", []))
        relevance = {str(key): float(value) for key, value in qrel.get("graded_relevance", {}).items()}

        per_query.append(
            {
                "query_id": query["query_id"],
                "track": query["track"],
                "recall@10": recall_at_k(retrieved_doc_ids, gold, 10),
                "mrr@10": mrr_at_k(retrieved_doc_ids, gold, 10),
                "ndcg@10": ndcg_at_k(retrieved_doc_ids, relevance, 10),
                "precision@5": precision_at_k(retrieved_doc_ids, gold, 5),
                "multi_hit_recall@10": multi_hit_recall(retrieved_doc_ids, supporting, 10),
            }
        )

    return {
        "summary": summarize_metrics(per_query),
        "by_track": metrics_by_track(per_query),
        "per_query": per_query,
    }


def save_retrieval_report(report: dict[str, Any], *, settings: Settings | None = None) -> Path:
    """Persist retrieval evaluation results as JSON and CSV reports."""

    settings = settings or get_settings()
    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    json_path = settings.eval_results_dir / f"retrieval_eval_{timestamp}.json"
    csv_path = settings.eval_results_dir / f"retrieval_eval_{timestamp}.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(report["per_query"]).to_csv(csv_path, index=False)
    return json_path


def render_retrieval_report(report: dict[str, Any]) -> str:
    """Render retrieval evaluation metrics as a compact markdown table."""

    lines = ["# Retrieval Eval", "", "| Scope | Metrics |", "| --- | --- |"]
    summary_metrics = ", ".join(f"{name}={value:.4f}" for name, value in report.get("summary", {}).items())
    lines.append(f"| overall | {summary_metrics} |")

    for track, metrics in sorted(report.get("by_track", {}).items()):
        metric_text = ", ".join(f"{name}={value:.4f}" for name, value in metrics.items())
        lines.append(f"| {track} | {metric_text} |")

    return "\n".join(lines)
