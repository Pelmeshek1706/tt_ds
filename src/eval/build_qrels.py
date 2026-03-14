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


def _optional_iso_date(value: object) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(value)[:10]


def _build_chunk_lookup(chunks: pd.DataFrame | None) -> dict[str, list[dict[str, Any]]]:
    if chunks is None or chunks.empty:
        return {}

    ordered = chunks.sort_values(["parent_doc_id", "chunk_index", "chunk_id"]).reset_index(drop=True)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for _, row in ordered.iterrows():
        grouped[str(row["parent_doc_id"])].append(
            {
                "chunk_id": str(row["chunk_id"]),
                "parent_doc_id": str(row["parent_doc_id"]),
                "chunk_index": int(row["chunk_index"]),
            }
        )
    return grouped


def _select_gold_chunks(
    doc_ids: list[str],
    *,
    chunk_lookup: dict[str, list[dict[str, Any]]],
) -> tuple[list[str], dict[str, str]]:
    gold_chunk_ids: list[str] = []
    chunk_parent_map: dict[str, str] = {}
    for doc_id in doc_ids:
        chunk_rows = chunk_lookup.get(str(doc_id), [])
        if not chunk_rows:
            continue
        chunk_id = str(chunk_rows[0]["chunk_id"])
        gold_chunk_ids.append(chunk_id)
        chunk_parent_map[chunk_id] = str(doc_id)
    return gold_chunk_ids, chunk_parent_map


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
    chunks: pd.DataFrame | None = None,
    settings: Settings | None = None,
    total_queries: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    settings = settings or get_settings()
    total_queries = total_queries or settings.default_eval_queries
    per_track = max(total_queries // 4, 1)
    chunk_lookup = _build_chunk_lookup(chunks)

    ordered = articles.sort_values(["date", "doc_id"]).reset_index(drop=True)
    queries: list[dict[str, Any]] = []
    qrels: list[dict[str, Any]] = []

    track_a_rows = ordered[ordered["keyword_count"] > 0].head(per_track)
    track_b_rows = ordered.sample(n=min(per_track, len(ordered)), random_state=7).sort_values("doc_id")
    track_c_rows = ordered[ordered["category_unclean"].astype(str).str.len() > 0].head(per_track)
    track_d_rows = _build_track_d_candidates(ordered)[:per_track]

    for track, rows, query_builder, query_type, tools in (
        ("A", track_a_rows.iterrows(), _keyword_query, "keyword", ["search_keyword"]),
        ("B", track_b_rows.iterrows(), _semantic_query, "semantic", ["search_hybrid"]),
        ("C", track_c_rows.iterrows(), _metadata_query, "metadata_aware", ["search_with_filters"]),
    ):
        for _, row in rows:
            query_id = stable_hash([track, row["doc_id"]], prefix="q-")
            query_text = query_builder(row)
            date_value = _optional_iso_date(row.get("date"))
            filters = (
                {
                    "category": row["category_unclean"],
                    "date_from": date_value,
                    "date_to": date_value,
                }
                if track == "C"
                else {}
            )
            gold_doc_ids = [str(row["doc_id"])]
            gold_chunk_ids, chunk_parent_map = _select_gold_chunks(gold_doc_ids, chunk_lookup=chunk_lookup)
            query_record = {
                "query_id": query_id,
                "track": track,
                "split": "test" if int(query_id[-1], 16) % 5 == 0 else "dev",
                "query": query_text,
                "text": query_text,
                "query_type": query_type,
                "retrieval_level": "article",
                "mode": "auto",
                "filters": filters,
                "gold_doc_ids": gold_doc_ids,
                "gold_chunk_ids": gold_chunk_ids,
                "metadata": {
                    "doc_id": str(row["doc_id"]),
                    "title": row["title"],
                },
                "category": filters.get("category"),
                "date_from": filters.get("date_from"),
                "date_to": filters.get("date_to"),
                "expected_tools": tools,
            }
            qrel_record = {
                "query_id": query_id,
                "gold_doc_ids": gold_doc_ids,
                "supporting_doc_ids": gold_doc_ids,
                "graded_relevance": {str(row["doc_id"]): 1.0},
                "gold_chunk_ids": gold_chunk_ids,
                "chunk_parent_map": chunk_parent_map,
            }
            queries.append(query_record)
            qrels.append(qrel_record)

    for keyword, frame in track_d_rows:
        doc_ids = [str(item) for item in frame["doc_id"].tolist()]
        titles = frame["title"].tolist()
        gold_chunk_ids, chunk_parent_map = _select_gold_chunks(doc_ids, chunk_lookup=chunk_lookup)
        query_id = stable_hash(["D", keyword, *doc_ids], prefix="q-")
        queries.append(
            {
                "query_id": query_id,
                "track": "D",
                "split": "test" if int(query_id[-1], 16) % 5 == 0 else "dev",
                "query": f"Porovnej souvisejici zpravy k tematu {keyword} a najdi hlavni clanky.",
                "text": f"Porovnej souvisejici zpravy k tematu {keyword} a najdi hlavni clanky.",
                "query_type": "multi_hop",
                "retrieval_level": "chunk" if gold_chunk_ids else "article",
                "mode": "auto",
                "filters": {},
                "gold_doc_ids": doc_ids,
                "gold_chunk_ids": gold_chunk_ids,
                "metadata": {
                    "keyword": keyword,
                    "titles": titles,
                },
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
                "gold_chunk_ids": gold_chunk_ids,
                "chunk_parent_map": chunk_parent_map,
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
    chunks: pd.DataFrame | None = None,
    settings: Settings | None = None,
    total_queries: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    queries, qrels = build_eval_dataset(
        articles,
        chunks=chunks,
        settings=settings,
        total_queries=total_queries,
    )
    save_eval_dataset(queries, qrels, settings=settings)
    return queries, qrels


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
