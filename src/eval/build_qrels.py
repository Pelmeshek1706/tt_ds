from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.settings import Settings, get_settings
from src.common.utils import stable_hash


def _keyword_query(row: pd.Series) -> str:
    keywords = row["keywords"][:3] if row["keywords"] else row["title"].split()[:4]
    return " ".join(keywords)


def _semantic_query(row: pd.Series) -> str:
    summary = row["summary"] or row["title"]
    return f"Ktery clanek popisuje tuto udalost: {summary[:180]}?"


def _metadata_query(row: pd.Series) -> str:
    topic = row["keywords"][0] if row["keywords"] else row["title"].split()[0]
    return f"Najdi clanek z kategorie {row['category_unclean']} o tematu {topic}"


def _build_track_d_candidates(articles: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    grouped: dict[str, list[pd.Series]] = defaultdict(list)
    for _, row in articles.iterrows():
        keys = row["keywords"][:2] if row["keywords"] else [row["category_unclean"]]
        for key in keys:
            grouped[str(key).lower()].append(row)

    candidates: list[tuple[str, pd.DataFrame]] = []
    for keyword, rows in grouped.items():
        if len(rows) < 2:
            continue
        frame = pd.DataFrame(rows).sort_values("date").head(2)
        if frame["doc_id"].nunique() < 2:
            continue
        candidates.append((keyword, frame))
    return sorted(candidates, key=lambda item: item[0])


def build_eval_dataset(
    articles: pd.DataFrame,
    *,
    settings: Settings | None = None,
    total_queries: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    settings = settings or get_settings()
    total_queries = total_queries or settings.default_eval_queries
    per_track = max(total_queries // 4, 1)

    ordered = articles.sort_values(["date", "doc_id"]).reset_index(drop=True)
    queries: list[dict[str, Any]] = []
    qrels: list[dict[str, Any]] = []

    track_a_rows = ordered[ordered["keyword_count"] > 0].head(per_track)
    track_b_rows = ordered.sample(n=min(per_track, len(ordered)), random_state=7).sort_values("doc_id")
    track_c_rows = ordered[ordered["category_unclean"].astype(str).str.len() > 0].head(per_track)
    track_d_rows = _build_track_d_candidates(ordered)[:per_track]

    for track, rows, query_builder, tools in (
        ("A", track_a_rows.iterrows(), _keyword_query, ["search_keyword"]),
        ("B", track_b_rows.iterrows(), _semantic_query, ["search_hybrid"]),
        ("C", track_c_rows.iterrows(), _metadata_query, ["search_with_filters"]),
    ):
        for _, row in rows:
            query_id = stable_hash([track, row["doc_id"]], prefix="q-")
            query_record = {
                "query_id": query_id,
                "track": track,
                "split": "test" if int(query_id[-1], 16) % 5 == 0 else "dev",
                "query": query_builder(row),
                "mode": "auto",
                "category": row["category_unclean"] if track == "C" else None,
                "date_from": row["date"][:10] if track == "C" and row["date"] else None,
                "date_to": row["date"][:10] if track == "C" and row["date"] else None,
                "expected_tools": tools,
            }
            qrel_record = {
                "query_id": query_id,
                "gold_doc_ids": [row["doc_id"]],
                "supporting_doc_ids": [row["doc_id"]],
                "graded_relevance": {row["doc_id"]: 1.0},
            }
            queries.append(query_record)
            qrels.append(qrel_record)

    for keyword, frame in track_d_rows:
        doc_ids = frame["doc_id"].tolist()
        titles = frame["title"].tolist()
        query_id = stable_hash(["D", keyword, *doc_ids], prefix="q-")
        queries.append(
            {
                "query_id": query_id,
                "track": "D",
                "split": "test" if int(query_id[-1], 16) % 5 == 0 else "dev",
                "query": f"Porovnej souvisejici zpravy k tematu {keyword} a najdi hlavni clanky.",
                "mode": "multi_hop",
                "category": None,
                "date_from": None,
                "date_to": None,
                "expected_tools": ["search_multi_hop"],
                "notes": titles,
            }
        )
        qrels.append(
            {
                "query_id": query_id,
                "gold_doc_ids": doc_ids,
                "supporting_doc_ids": doc_ids,
                "graded_relevance": {doc_id: 1.0 for doc_id in doc_ids},
            }
        )

    return queries[:total_queries], qrels[:total_queries]


def save_eval_dataset(
    queries: list[dict[str, Any]],
    qrels: list[dict[str, Any]],
    *,
    settings: Settings | None = None,
) -> None:
    settings = settings or get_settings()
    settings.eval_queries_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in queries),
        encoding="utf-8",
    )
    settings.eval_qrels_path.write_text(
        "\n".join(json.dumps(item, ensure_ascii=False) for item in qrels),
        encoding="utf-8",
    )


def build_and_save_eval_dataset(
    articles: pd.DataFrame,
    *,
    settings: Settings | None = None,
    total_queries: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    queries, qrels = build_eval_dataset(
        articles,
        settings=settings,
        total_queries=total_queries,
    )
    save_eval_dataset(queries, qrels, settings=settings)
    return queries, qrels


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
