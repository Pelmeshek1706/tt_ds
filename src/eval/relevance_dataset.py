from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class EvaluationQuery:
    query_id: str
    text: str
    query_type: str
    track: str = "legacy"
    retrieval_level: str = "article"
    mode: str = "auto"
    filters: dict[str, Any] = field(default_factory=dict)
    gold_doc_ids: list[str] = field(default_factory=list)
    gold_chunk_ids: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class QrelEntry:
    query_id: str
    doc_id: str
    relevance: float
    level: str = "article"
    parent_id: str | None = None


def load_queries(path: Path) -> list[EvaluationQuery]:
    queries: list[EvaluationQuery] = []
    if not path.exists():
        return queries
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            filters = row.get("filters") or {}
            queries.append(
                EvaluationQuery(
                    query_id=row["query_id"],
                    text=row.get("text", row.get("query", "")),
                    query_type=row.get("query_type", "unknown"),
                    track=row.get("track", "legacy"),
                    retrieval_level=row.get("retrieval_level", "article"),
                    mode=row.get("mode", "auto"),
                    filters=filters,
                    gold_doc_ids=row.get("gold_doc_ids", []) or [],
                    gold_chunk_ids=row.get("gold_chunk_ids", []) or [],
                    metadata=row.get("metadata", {}) or {},
                )
            )
    return queries


def load_qrel_rows(path: Path) -> list[QrelEntry]:
    rows: list[QrelEntry] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            payload = json.loads(line)

            for doc_id, relevance in (payload.get("graded_relevance") or {}).items():
                rows.append(
                    QrelEntry(
                        query_id=payload["query_id"],
                        doc_id=str(doc_id),
                        relevance=float(relevance),
                        level="article",
                    )
                )

            chunk_parent_map = payload.get("chunk_parent_map") or {}
            for chunk_id in payload.get("gold_chunk_ids", []) or []:
                rows.append(
                    QrelEntry(
                        query_id=payload["query_id"],
                        doc_id=str(chunk_id),
                        relevance=1.0,
                        level="chunk",
                        parent_id=chunk_parent_map.get(chunk_id),
                    )
                )
    return rows


def group_qrels_by_query(qrel_rows: list[QrelEntry]) -> dict[str, list[QrelEntry]]:
    grouped: dict[str, list[QrelEntry]] = {}
    for row in qrel_rows:
        grouped.setdefault(row.query_id, []).append(row)
    return grouped
