from __future__ import annotations

import json
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path
from typing import Any

from src.common.settings import Settings, get_settings
from src.eval.metrics import mrr_at_k, ndcg_at_k, summarize_metrics
from src.eval.relevance_dataset import (
    EvaluationQuery,
    QrelEntry,
    group_qrels_by_query,
    load_qrel_rows,
    load_queries,
)
from src.retrieval.retrievers import RetrievalService, get_retrieval_service
from src.retrieval.schemas import SearchHit, SearchRequest


def _matches_filters(hit: SearchHit, filters: dict[str, Any]) -> bool:
    if not filters:
        return True

    category = filters.get("category")
    if category is not None:
        category_candidates = {
            str(hit.category).strip().lower() if hit.category is not None else "",
            str(hit.category_unclean).strip().lower() if hit.category_unclean else "",
        }
        if str(category).strip().lower() not in category_candidates:
            return False

    keywords = [str(item).strip().lower() for item in filters.get("keywords", []) if str(item).strip()]
    if keywords:
        hit_keywords = {str(item).strip().lower() for item in (hit.metadata.get("keywords") or [])}
        if not hit_keywords.intersection(keywords):
            return False

    hit_date = (hit.date or "")[:10]
    date_from = filters.get("date_from")
    if date_from and hit_date and hit_date < str(date_from):
        return False
    date_to = filters.get("date_to")
    return not (date_to and hit_date and hit_date > str(date_to))


def parent_id_for_hit(hit: SearchHit) -> str:
    return hit.parent_doc_id or hit.doc_id


def chunk_id_for_hit(hit: SearchHit) -> str:
    return str(hit.metadata.get("record_id") or hit.doc_id)


def evaluate_article_query(
    query: EvaluationQuery,
    hits: list[SearchHit],
    qrel_rows: list[QrelEntry],
    top_k: int,
) -> dict[str, float]:
    article_qrels = [row for row in qrel_rows if row.level == "article"]
    relevance_map = {row.doc_id: float(row.relevance) for row in article_qrels}
    ranked_doc_ids = [hit.doc_id for hit in hits[:top_k]]
    positive_ids = {row.doc_id for row in article_qrels if row.relevance > 0}

    result = {
        "Recall@10": len(set(ranked_doc_ids) & positive_ids) / len(positive_ids) if positive_ids else 0.0,
        "MRR": mrr_at_k(ranked_doc_ids, positive_ids, top_k),
        "nDCG@10": ndcg_at_k(ranked_doc_ids, relevance_map, min(10, top_k)),
    }
    if query.filters:
        result["FilterCompliance@10"] = (
            sum(1 for hit in hits[:top_k] if _matches_filters(hit, query.filters)) / max(len(hits[:top_k]), 1)
        )
    return result


def evaluate_chunk_query(
    query: EvaluationQuery,
    hits: list[SearchHit],
    qrel_rows: list[QrelEntry],
    top_k: int,
) -> dict[str, float]:
    chunk_rows = [row for row in qrel_rows if row.level == "chunk"]
    gold_chunk_ids = {row.doc_id for row in chunk_rows if row.relevance > 0}
    gold_parent_ids = {row.parent_id for row in chunk_rows if row.parent_id}
    if not gold_parent_ids:
        gold_parent_ids = set(query.gold_doc_ids)

    found_chunk_ids = [chunk_id_for_hit(hit) for hit in hits[:top_k]]
    found_parent_ids = [parent_id_for_hit(hit) for hit in hits[:top_k]]

    return {
        "ChunkRecall@10": len(set(found_chunk_ids) & gold_chunk_ids) / len(gold_chunk_ids) if gold_chunk_ids else 0.0,
        "SupportDocRecall@10": (
            len(set(found_parent_ids) & gold_parent_ids) / len(gold_parent_ids) if gold_parent_ids else 0.0
        ),
        "AllSupportDocsFound@10": (
            1.0 if gold_parent_ids and gold_parent_ids.issubset(set(found_parent_ids)) else 0.0
        ),
        "MRR": mrr_at_k(found_parent_ids, gold_parent_ids, top_k)
        if gold_parent_ids
        else mrr_at_k(found_chunk_ids, gold_chunk_ids, top_k),
    }


def aggregate_metric_dicts(rows: list[dict[str, Any]]) -> dict[str, float]:
    return summarize_metrics(rows)


def render_markdown(results: dict[str, dict[str, Any]]) -> str:
    lines = ["# Track Benchmark Results", ""]
    for mode, payload in results.items():
        lines.append(f"## {mode}")
        lines.append("")
        lines.append("| Track | Metrics |")
        lines.append("| --- | --- |")
        for track, metrics in payload["tracks"].items():
            metric_text = ", ".join(f"{name}={value:.4f}" for name, value in metrics.items())
            lines.append(f"| {track} | {metric_text} |")
        overall_text = ", ".join(f"{name}={value:.4f}" for name, value in payload["overall"].items())
        lines.append(f"| overall | {overall_text} |")
        lines.append("")
    return "\n".join(lines)


def benchmark_summary(
    *,
    queries_path: Path,
    qrels_path: Path,
) -> dict[str, Any]:
    queries = load_queries(queries_path)
    qrel_rows = load_qrel_rows(qrels_path)
    track_counts = defaultdict(int)
    for query in queries:
        track_counts[query.track] += 1

    article_qrels = sum(1 for row in qrel_rows if row.level == "article")
    chunk_qrels = sum(1 for row in qrel_rows if row.level == "chunk")
    return {
        "queries": len(queries),
        "qrels": len(qrel_rows),
        "track_counts": dict(sorted(track_counts.items())),
        "article_qrels": article_qrels,
        "chunk_qrels": chunk_qrels,
    }


def render_summary(summary: dict[str, Any]) -> str:
    lines = ["# Track Benchmark Summary", ""]
    lines.append(f"- Queries: {summary['queries']}")
    lines.append(f"- Qrels: {summary['qrels']}")
    for track, count in summary["track_counts"].items():
        lines.append(f"- Track {track} queries: {count}")
    lines.append(f"- Article-level qrels: {summary['article_qrels']}")
    lines.append(f"- Chunk-level qrels: {summary['chunk_qrels']}")
    return "\n".join(lines)


def parse_modes(raw_modes: str) -> list[str]:
    return [mode.strip() for mode in raw_modes.split(",") if mode.strip()]


def search_for_query(
    query: EvaluationQuery,
    *,
    mode: str,
    retrieval_service: RetrievalService,
    top_k: int,
) -> list[SearchHit]:
    request_mode = query.mode if mode == "auto" and query.mode != "auto" else mode
    filters = query.filters

    request = SearchRequest(
        query=query.text,
        mode=request_mode,
        top_k=top_k,
        category=filters.get("category"),
        keywords=filters.get("keywords", []),
        query_type=query.query_type,
        date_from=date.fromisoformat(filters["date_from"]) if filters.get("date_from") else None,
        date_to=date.fromisoformat(filters["date_to"]) if filters.get("date_to") else None,
        use_chunks=query.retrieval_level == "chunk",
    )
    return retrieval_service.search(request).hits


def benchmark_retrieval_modes(
    *,
    queries_path,
    qrels_path,
    retrieval_service: RetrievalService | None = None,
    modes: list[str] | None = None,
    top_k: int = 10,
) -> dict[str, dict[str, Any]]:
    retrieval_service = retrieval_service or get_retrieval_service()
    queries = load_queries(queries_path)
    qrels_by_query = group_qrels_by_query(load_qrel_rows(qrels_path))
    results: dict[str, dict[str, Any]] = {}

    for mode in modes or ["auto"]:
        per_track: dict[str, list[dict[str, float]]] = defaultdict(list)
        per_query_rows: list[dict[str, Any]] = []

        for query in queries:
            hits = search_for_query(query, mode=mode, retrieval_service=retrieval_service, top_k=top_k)
            qrel_rows = qrels_by_query.get(query.query_id, [])
            if query.retrieval_level == "chunk":
                metrics = evaluate_chunk_query(query, hits, qrel_rows, top_k)
            else:
                metrics = evaluate_article_query(query, hits, qrel_rows, top_k)
            per_track[query.track].append(metrics)
            per_query_rows.append({"query_id": query.query_id, "track": query.track, "mode": mode, **metrics})

        results[mode] = {
            "tracks": {track: aggregate_metric_dicts(rows) for track, rows in sorted(per_track.items())},
            "overall": aggregate_metric_dicts(per_query_rows),
            "per_query": per_query_rows,
        }
    return results


def save_benchmark_report(
    results: dict[str, dict[str, Any]],
    *,
    settings: Settings | None = None,
    prefix: str = "retrieval_benchmark",
    summary: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    settings = settings or get_settings()
    settings.eval_results_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    json_path = settings.eval_results_dir / f"{prefix}_{timestamp}.json"
    markdown_path = settings.eval_results_dir / f"{prefix}_{timestamp}.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_parts = []
    if summary is not None:
        markdown_parts.append(render_summary(summary))
    markdown_parts.append(render_markdown(results))
    markdown_path.write_text("\n\n".join(markdown_parts), encoding="utf-8")
    return json_path, markdown_path
