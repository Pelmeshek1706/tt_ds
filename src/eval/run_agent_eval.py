from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.agent.agent_factory import AgentService, get_agent_service
from src.common.settings import Settings, get_settings
from src.eval.build_qrels import load_jsonl
from src.eval.metrics import metrics_by_track, summarize_metrics
from src.retrieval.schemas import AgentRequest


def evaluate_agent(
    *,
    settings: Settings | None = None,
    agent_service: AgentService | None = None,
) -> dict[str, Any]:
    """Evaluate agent tool selection and evidence coverage on tracks C and D."""

    settings = settings or get_settings()
    agent_service = agent_service or get_agent_service()
    queries = [item for item in load_jsonl(settings.eval_queries_path) if item["track"] in {"C", "D"}]
    qrels = {item["query_id"]: item for item in load_jsonl(settings.eval_qrels_path)}

    per_query: list[dict[str, Any]] = []
    for query in queries:
        started = time.perf_counter()
        response = agent_service.answer(AgentRequest(query=query["query"], top_k=settings.top_k_rerank))
        elapsed_ms = (time.perf_counter() - started) * 1000
        qrel = qrels[query["query_id"]]
        expected_tools = set(query.get("expected_tools", []))
        called_tools = {item.name for item in response.tool_calls}
        source_doc_ids = {item.doc_id for item in response.sources}
        gold_doc_ids = set(qrel["gold_doc_ids"])
        supporting_doc_ids = set(qrel.get("supporting_doc_ids", []))

        per_query.append(
            {
                "query_id": query["query_id"],
                "track": query["track"],
                "success_rate": 1.0 if source_doc_ids & gold_doc_ids else 0.0,
                "tool_selection_accuracy": 1.0 if not expected_tools or expected_tools & called_tools else 0.0,
                "avg_tool_calls": float(len(response.tool_calls)),
                "latency_ms": round(elapsed_ms, 2),
                "multi_hit_recall": (
                    len(source_doc_ids & supporting_doc_ids) / len(supporting_doc_ids) if supporting_doc_ids else 0.0
                ),
                "answer_has_sources": 1.0 if response.sources else 0.0,
            }
        )

    return {
        "summary": summarize_metrics(per_query),
        "by_track": metrics_by_track(per_query),
        "per_query": per_query,
    }


def save_agent_report(report: dict[str, Any], *, settings: Settings | None = None) -> Path:
    """Persist agent evaluation results as JSON and CSV reports."""

    settings = settings or get_settings()
    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    json_path = settings.eval_results_dir / f"agent_eval_{timestamp}.json"
    csv_path = settings.eval_results_dir / f"agent_eval_{timestamp}.csv"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(report["per_query"]).to_csv(csv_path, index=False)
    return json_path


def render_agent_report(report: dict[str, Any]) -> str:
    """Render agent evaluation metrics as a compact markdown table."""

    lines = ["# Agent Eval", "", "| Scope | Metrics |", "| --- | --- |"]
    summary_metrics = ", ".join(f"{name}={value:.4f}" for name, value in report.get("summary", {}).items())
    lines.append(f"| overall | {summary_metrics} |")

    for track, metrics in sorted(report.get("by_track", {}).items()):
        metric_text = ", ".join(f"{name}={value:.4f}" for name, value in metrics.items())
        lines.append(f"| {track} | {metric_text} |")

    return "\n".join(lines)
