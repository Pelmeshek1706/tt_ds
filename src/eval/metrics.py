from __future__ import annotations

import math
from collections import defaultdict
from typing import Any


def recall_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    if not gold:
        return 0.0
    return len(set(retrieved[:k]) & gold) / len(gold)


def precision_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    if k <= 0:
        return 0.0
    return len(set(retrieved[:k]) & gold) / min(k, max(len(retrieved[:k]), 1))


def mrr_at_k(retrieved: list[str], gold: set[str], k: int) -> float:
    for rank, doc_id in enumerate(retrieved[:k], start=1):
        if doc_id in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevance: dict[str, float], k: int) -> float:
    def dcg(items: list[str]) -> float:
        total = 0.0
        for rank, doc_id in enumerate(items[:k], start=1):
            gain = relevance.get(doc_id, 0.0)
            total += gain / math.log2(rank + 1)
        return total

    ideal = sorted(relevance, key=lambda doc_id: relevance[doc_id], reverse=True)
    ideal_dcg = dcg(ideal)
    if ideal_dcg == 0:
        return 0.0
    return dcg(retrieved) / ideal_dcg


def multi_hit_recall(retrieved: list[str], supporting_doc_ids: set[str], k: int) -> float:
    if not supporting_doc_ids:
        return 0.0
    return len(set(retrieved[:k]) & supporting_doc_ids) / len(supporting_doc_ids)


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {}
    keys = [key for key in rows[0] if key not in {"query_id", "track"}]
    return {key: round(sum(float(row[key]) for row in rows) / len(rows), 4) for key in keys}


def metrics_by_track(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["track"]].append(row)
    return {track: summarize_metrics(values) for track, values in grouped.items()}
