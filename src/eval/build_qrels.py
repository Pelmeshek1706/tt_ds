from __future__ import annotations

import calendar
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

from src.common.settings import Settings, get_settings
from src.common.utils import stable_hash
from src.retrieval.lexical import lexical_normalize, tokenize_for_bm25

STOPWORDS = {
    "a",
    "aby",
    "ale",
    "ani",
    "asi",
    "bez",
    "bude",
    "budou",
    "by",
    "byl",
    "byla",
    "byly",
    "co",
    "dalsi",
    "další",
    "dnes",
    "ho",
    "i",
    "jak",
    "je",
    "jeho",
    "jejich",
    "jen",
    "jsou",
    "jste",
    "kde",
    "kolem",
    "ktere",
    "ktereho",
    "kterou",
    "který",
    "která",
    "které",
    "na",
    "nad",
    "ne",
    "nebo",
    "než",
    "od",
    "opakovaně",
    "po",
    "pod",
    "podle",
    "pro",
    "se",
    "si",
    "sice",
    "své",
    "svych",
    "svých",
    "tak",
    "také",
    "tema",
    "tematu",
    "tento",
    "to",
    "u",
    "uz",
    "už",
    "v",
    "ve",
    "vice",
    "více",
    "vsak",
    "však",
    "z",
    "za",
    "ze",
}

SEMANTIC_TEMPLATES = (
    "Ktera zprava vysvetluje, co se deje kolem {anchor} a proc je zmineno tema {extra}?",
    "Najdi clanek, ktery popisuje vyvoj kolem {anchor} ve vztahu k tematu {extra}.",
    "Kde je popsana udalost spojena s tematy {anchor} a {extra}?",
)

METADATA_TEMPLATES = (
    "Najdi zpravy z rubriky {category} v obdobi {month_label} o tematu {anchor}.",
    "{category} {month_label} {anchor}",
)

MULTI_HOP_TEMPLATES = (
    "Porovnej souvisejici zpravy z rubriky {category} o tematu {anchor} a najdi hlavni dukazy.",
    "Srovnej, jak ruzne clanky v rubrice {category} zachycuji tema {anchor}.",
)

MAX_RELATED_DOCS = 3
MAX_MULTI_HOP_TERM_DOC_FREQ = 18


def _is_valid_anchor(value: str) -> bool:
    token = value.strip().lower()
    return bool(token) and len(token) >= 4 and not token.isdigit() and token not in STOPWORDS


def _template_index(seed: object, size: int) -> int:
    return int(stable_hash([str(seed)])[-2:], 16) % size


def _keyword_query(row: pd.Series) -> str:
    anchors = _anchor_terms(row)
    lexical_keywords = _keyword_phrases(row)
    parts = lexical_keywords[:2] + anchors[:2]
    if not parts:
        parts = [token for token in tokenize_for_bm25(str(row["title"])) if _is_valid_anchor(token)][:4]
    return " ".join(dict.fromkeys(parts[:4]))


def _semantic_query(row: pd.Series) -> str:
    anchors = _anchor_terms(row, limit=4)
    anchor = anchors[0] if anchors else lexical_normalize(str(row["title"])).split(" ")[0]
    extra = anchors[1] if len(anchors) > 1 else row["category_unclean"]
    template = SEMANTIC_TEMPLATES[_template_index(row["doc_id"], len(SEMANTIC_TEMPLATES))]
    return template.format(anchor=anchor, extra=extra)


def _metadata_query(row: pd.Series, *, month_label: str) -> str:
    anchors = _anchor_terms(row, limit=3)
    anchor = anchors[0] if anchors else lexical_normalize(str(row["title"])).split(" ")[0]
    category = lexical_normalize(str(row["category_unclean"]))
    template = METADATA_TEMPLATES[_template_index(row["doc_id"], len(METADATA_TEMPLATES))]
    return template.format(category=category, month_label=month_label, anchor=anchor)


def _content_haystack(row: pd.Series) -> str:
    keywords = " ".join(str(item) for item in (row["keywords"] or []))
    return lexical_normalize(f"{row['title']} {row['summary']} {row['body']} {keywords}")


def _keyword_phrases(row: pd.Series) -> list[str]:
    phrases: list[str] = []
    for raw_value in row["keywords"] or []:
        phrase = lexical_normalize(str(raw_value))
        parts = [token for token in phrase.split() if _is_valid_anchor(token)]
        normalized = " ".join(parts[:3]).strip()
        if normalized and normalized not in phrases:
            phrases.append(normalized)
    return phrases


def _title_terms(row: pd.Series, *, limit: int = 6) -> list[str]:
    terms: list[str] = []
    for token in tokenize_for_bm25(str(row["title"])):
        if _is_valid_anchor(token) and token not in terms:
            terms.append(token)
        if len(terms) >= limit:
            break
    return terms


def _summary_terms(row: pd.Series, *, limit: int = 6) -> list[str]:
    terms: list[str] = []
    for token in tokenize_for_bm25(str(row["summary"])):
        if _is_valid_anchor(token) and token not in terms:
            terms.append(token)
        if len(terms) >= limit:
            break
    return terms


def _anchor_terms(row: pd.Series, *, limit: int = 6) -> list[str]:
    ordered = _keyword_phrases(row) + _title_terms(row, limit=limit) + _summary_terms(row, limit=limit)
    anchors: list[str] = []
    for item in ordered:
        if item not in anchors:
            anchors.append(item)
        if len(anchors) >= limit:
            break
    return anchors


def _month_window(row: pd.Series) -> tuple[str | None, str | None, str | None]:
    value = row.get("date")
    if value is None or pd.isna(value):
        return None, None, None
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        return None, None, None
    month_start = timestamp.replace(day=1)
    last_day = calendar.monthrange(month_start.year, month_start.month)[1]
    month_end = timestamp.replace(day=last_day)
    return month_start.strftime("%Y-%m-%d"), month_end.strftime("%Y-%m-%d"), month_start.strftime("%Y-%m")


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
                "lexical_haystack": lexical_normalize(str(row.get("full_text", "") or row.get("body", ""))),
            }
        )
    return grouped


def _select_gold_chunks(
    doc_ids: list[str],
    *,
    chunk_lookup: dict[str, list[dict[str, Any]]],
    anchor_terms: list[str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    gold_chunk_ids: list[str] = []
    chunk_parent_map: dict[str, str] = {}
    anchors = [term for term in (anchor_terms or []) if term]
    for doc_id in doc_ids:
        chunk_rows = chunk_lookup.get(str(doc_id), [])
        if not chunk_rows:
            continue
        selected_chunk = chunk_rows[0]
        for chunk_row in chunk_rows:
            haystack = chunk_row.get("lexical_haystack", "")
            if anchors and any(anchor in haystack for anchor in anchors):
                selected_chunk = chunk_row
                break
        chunk_id = str(selected_chunk["chunk_id"])
        gold_chunk_ids.append(chunk_id)
        chunk_parent_map[chunk_id] = str(doc_id)
    return gold_chunk_ids, chunk_parent_map


def _balanced_rows(frame: pd.DataFrame, *, limit: int) -> list[pd.Series]:
    buckets: dict[str, list[pd.Series]] = defaultdict(list)
    for _, row in frame.sort_values(["category_unclean", "doc_id"]).iterrows():
        buckets[str(row["category_unclean"])].append(row)

    selected: list[pd.Series] = []
    while buckets and len(selected) < limit:
        empty: list[str] = []
        for category in sorted(buckets):
            bucket = buckets[category]
            if not bucket:
                empty.append(category)
                continue
            selected.append(bucket.pop(0))
            if len(selected) >= limit:
                break
            if not bucket:
                empty.append(category)
        for category in empty:
            if not buckets.get(category):
                buckets.pop(category, None)
    return selected


def _find_related_doc_ids(
    articles: pd.DataFrame,
    row: pd.Series,
    *,
    anchor_terms: list[str],
    require_category: bool = False,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = MAX_RELATED_DOCS,
) -> list[tuple[str, float]]:
    if not anchor_terms:
        return [(str(row["doc_id"]), 2.0)]

    current_doc_id = str(row["doc_id"])
    current_category = str(row["category_unclean"])
    candidates: list[tuple[str, float, int]] = []

    for _, candidate in articles.iterrows():
        if require_category and str(candidate["category_unclean"]) != current_category:
            continue
        candidate_date = _optional_iso_date(candidate.get("date"))
        if date_from and (not candidate_date or candidate_date < date_from):
            continue
        if date_to and (not candidate_date or candidate_date > date_to):
            continue

        haystack = candidate["_lexical_haystack"]
        match_count = sum(1 for term in anchor_terms if term in haystack)
        if str(candidate["doc_id"]) == current_doc_id:
            candidates.append((current_doc_id, 2.0, max(match_count, 1)))
            continue
        if match_count <= 0:
            continue
        candidates.append((str(candidate["doc_id"]), 1.0, match_count))

    candidates.sort(key=lambda item: (item[1], item[2], item[0]), reverse=True)
    related: list[tuple[str, float]] = []
    seen: set[str] = set()
    for doc_id, relevance, _ in candidates:
        if doc_id in seen:
            continue
        seen.add(doc_id)
        related.append((doc_id, relevance))
        if len(related) >= limit:
            break
    return related or [(current_doc_id, 2.0)]


def _build_track_d_candidates(
    articles: pd.DataFrame,
    *,
    excluded_doc_ids: set[str],
    per_track: int,
) -> list[dict[str, Any]]:
    eligible = articles[~articles["doc_id"].astype(str).isin(excluded_doc_ids)]
    groups: dict[tuple[str, str], list[pd.Series]] = defaultdict(list)

    for _, row in eligible.iterrows():
        category = str(row["category_unclean"]).strip()
        anchor_terms = list(dict.fromkeys(_title_terms(row, limit=8) + _summary_terms(row, limit=8)))
        for term in anchor_terms:
            groups[(category, term)].append(row)

    candidates: list[dict[str, Any]] = []
    for (category, term), rows in groups.items():
        unique_rows: dict[str, pd.Series] = {}
        for row in rows:
            unique_rows[str(row["doc_id"])] = row
        if not (2 <= len(unique_rows) <= MAX_MULTI_HOP_TERM_DOC_FREQ):
            continue

        ordered_rows = sorted(
            unique_rows.values(),
            key=lambda row: (_optional_iso_date(row.get("date")) or "", str(row["doc_id"])),
        )
        for left, right in zip(ordered_rows, ordered_rows[1:], strict=False):
            doc_ids = [str(left["doc_id"]), str(right["doc_id"])]
            if len(set(doc_ids)) < 2:
                continue
            candidates.append(
                {
                    "anchor_term": term,
                    "category": category,
                    "doc_ids": doc_ids,
                    "rows": [left, right],
                    "df": len(unique_rows),
                }
            )

    candidates.sort(key=lambda item: (item["df"], item["category"], item["anchor_term"], tuple(item["doc_ids"])))

    selected: list[dict[str, Any]] = []
    used_doc_ids: set[str] = set()
    for enforce_fresh_docs in (True, False):
        for candidate in candidates:
            doc_ids = set(candidate["doc_ids"])
            if enforce_fresh_docs and doc_ids & used_doc_ids:
                continue
            if any(current["doc_ids"] == candidate["doc_ids"] for current in selected):
                continue
            selected.append(candidate)
            used_doc_ids.update(doc_ids)
            if len(selected) >= per_track:
                return selected
    return selected


def _prepare_articles(articles: pd.DataFrame) -> pd.DataFrame:
    prepared = articles.copy()
    prepared["_lexical_haystack"] = prepared.apply(_content_haystack, axis=1)
    prepared["_anchor_terms"] = prepared.apply(_anchor_terms, axis=1)
    return prepared


def build_eval_dataset(
    articles: pd.DataFrame,
    *,
    chunks: pd.DataFrame | None = None,
    settings: Settings | None = None,
    total_queries: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build a balanced A/B/C/D benchmark with article- and chunk-level qrels."""

    settings = settings or get_settings()
    total_queries = total_queries or settings.default_eval_queries
    per_track = max(total_queries // 4, 1)
    chunk_lookup = _build_chunk_lookup(chunks)

    ordered = _prepare_articles(articles).sort_values(["category_unclean", "doc_id"]).reset_index(drop=True)
    queries: list[dict[str, Any]] = []
    qrels: list[dict[str, Any]] = []
    used_doc_ids: set[str] = set()

    track_a_candidates = ordered[
        ordered["_anchor_terms"].map(bool)
    ]
    track_a_rows = _balanced_rows(track_a_candidates, limit=per_track)
    for row in track_a_rows:
        anchor_terms = row["_anchor_terms"][:4]
        related_docs = _find_related_doc_ids(ordered, row, anchor_terms=anchor_terms)
        query_id = stable_hash(["A", row["doc_id"]], prefix="q-")
        query_text = _keyword_query(row)
        gold_doc_ids = [doc_id for doc_id, _ in related_docs]
        gold_chunk_ids, chunk_parent_map = _select_gold_chunks(
            gold_doc_ids,
            chunk_lookup=chunk_lookup,
            anchor_terms=anchor_terms,
        )
        queries.append(
            {
                "query_id": query_id,
                "track": "A",
                "split": "test" if int(query_id[-1], 16) % 5 == 0 else "dev",
                "query": query_text,
                "text": query_text,
                "query_type": "keyword",
                "retrieval_level": "article",
                "mode": "auto",
                "filters": {},
                "gold_doc_ids": gold_doc_ids,
                "gold_chunk_ids": gold_chunk_ids,
                "metadata": {
                    "doc_id": str(row["doc_id"]),
                    "title": row["title"],
                    "anchor_terms": anchor_terms,
                },
                "category": None,
                "date_from": None,
                "date_to": None,
                "expected_tools": ["search_keyword"],
            }
        )
        qrels.append(
            {
                "query_id": query_id,
                "gold_doc_ids": gold_doc_ids,
                "supporting_doc_ids": gold_doc_ids,
                "graded_relevance": {doc_id: relevance for doc_id, relevance in related_docs},
                "gold_chunk_ids": gold_chunk_ids,
                "chunk_parent_map": chunk_parent_map,
            }
        )
        used_doc_ids.add(str(row["doc_id"]))

    track_b_candidates = ordered[
        ~ordered["doc_id"].astype(str).isin(used_doc_ids) & ordered["_anchor_terms"].map(bool)
    ]
    track_b_rows = _balanced_rows(track_b_candidates, limit=per_track)
    for row in track_b_rows:
        anchor_terms = row["_anchor_terms"][:4]
        related_docs = _find_related_doc_ids(ordered, row, anchor_terms=anchor_terms[:2] or anchor_terms)
        query_id = stable_hash(["B", row["doc_id"]], prefix="q-")
        query_text = _semantic_query(row)
        gold_doc_ids = [doc_id for doc_id, _ in related_docs]
        gold_chunk_ids, chunk_parent_map = _select_gold_chunks(
            gold_doc_ids,
            chunk_lookup=chunk_lookup,
            anchor_terms=anchor_terms,
        )
        queries.append(
            {
                "query_id": query_id,
                "track": "B",
                "split": "test" if int(query_id[-1], 16) % 5 == 0 else "dev",
                "query": query_text,
                "text": query_text,
                "query_type": "semantic",
                "retrieval_level": "article",
                "mode": "auto",
                "filters": {},
                "gold_doc_ids": gold_doc_ids,
                "gold_chunk_ids": gold_chunk_ids,
                "metadata": {
                    "doc_id": str(row["doc_id"]),
                    "title": row["title"],
                    "anchor_terms": anchor_terms,
                },
                "category": None,
                "date_from": None,
                "date_to": None,
                "expected_tools": ["search_hybrid"],
            }
        )
        qrels.append(
            {
                "query_id": query_id,
                "gold_doc_ids": gold_doc_ids,
                "supporting_doc_ids": gold_doc_ids,
                "graded_relevance": {doc_id: relevance for doc_id, relevance in related_docs},
                "gold_chunk_ids": gold_chunk_ids,
                "chunk_parent_map": chunk_parent_map,
            }
        )
        used_doc_ids.add(str(row["doc_id"]))

    track_c_candidates = ordered[
        ~ordered["doc_id"].astype(str).isin(used_doc_ids)
        & ordered["category_unclean"].astype(str).str.len().gt(0)
        & ordered["date"].notna()
        & ordered["_anchor_terms"].map(bool)
    ]
    track_c_rows = _balanced_rows(track_c_candidates, limit=per_track)
    for row in track_c_rows:
        date_from, date_to, month_label = _month_window(row)
        if not (date_from and date_to and month_label):
            continue
        anchor_terms = row["_anchor_terms"][:4]
        related_docs = _find_related_doc_ids(
            ordered,
            row,
            anchor_terms=anchor_terms[:2] or anchor_terms,
            require_category=True,
            date_from=date_from,
            date_to=date_to,
        )
        query_id = stable_hash(["C", row["doc_id"]], prefix="q-")
        query_text = _metadata_query(row, month_label=month_label)
        filters = {
            "category": row["category_unclean"],
            "date_from": date_from,
            "date_to": date_to,
        }
        gold_doc_ids = [doc_id for doc_id, _ in related_docs]
        gold_chunk_ids, chunk_parent_map = _select_gold_chunks(
            gold_doc_ids,
            chunk_lookup=chunk_lookup,
            anchor_terms=anchor_terms,
        )
        queries.append(
            {
                "query_id": query_id,
                "track": "C",
                "split": "test" if int(query_id[-1], 16) % 5 == 0 else "dev",
                "query": query_text,
                "text": query_text,
                "query_type": "metadata_aware",
                "retrieval_level": "article",
                "mode": "auto",
                "filters": filters,
                "gold_doc_ids": gold_doc_ids,
                "gold_chunk_ids": gold_chunk_ids,
                "metadata": {
                    "doc_id": str(row["doc_id"]),
                    "title": row["title"],
                    "anchor_terms": anchor_terms,
                    "month": month_label,
                },
                "category": filters["category"],
                "date_from": filters["date_from"],
                "date_to": filters["date_to"],
                "expected_tools": ["search_with_filters"],
            }
        )
        qrels.append(
            {
                "query_id": query_id,
                "gold_doc_ids": gold_doc_ids,
                "supporting_doc_ids": gold_doc_ids,
                "graded_relevance": {doc_id: relevance for doc_id, relevance in related_docs},
                "gold_chunk_ids": gold_chunk_ids,
                "chunk_parent_map": chunk_parent_map,
            }
        )
        used_doc_ids.add(str(row["doc_id"]))

    track_d_rows = _build_track_d_candidates(ordered, excluded_doc_ids=used_doc_ids, per_track=per_track)
    for candidate in track_d_rows:
        doc_ids = candidate["doc_ids"]
        titles = [row["title"] for row in candidate["rows"]]
        anchor_term = candidate["anchor_term"]
        category = lexical_normalize(candidate["category"])
        template = MULTI_HOP_TEMPLATES[len(queries) % len(MULTI_HOP_TEMPLATES)]
        query_text = template.format(category=category, anchor=anchor_term)
        gold_chunk_ids, chunk_parent_map = _select_gold_chunks(
            doc_ids,
            chunk_lookup=chunk_lookup,
            anchor_terms=[anchor_term],
        )
        query_id = stable_hash(["D", anchor_term, *doc_ids], prefix="q-")
        queries.append(
            {
                "query_id": query_id,
                "track": "D",
                "split": "test" if int(query_id[-1], 16) % 5 == 0 else "dev",
                "query": query_text,
                "text": query_text,
                "query_type": "multi_hop",
                "retrieval_level": "chunk" if gold_chunk_ids else "article",
                "mode": "auto",
                "filters": {},
                "gold_doc_ids": doc_ids,
                "gold_chunk_ids": gold_chunk_ids,
                "metadata": {
                    "keyword": anchor_term,
                    "category": category,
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
    """Persist benchmark queries and qrels as JSONL artifacts."""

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
    """Convenience wrapper that builds and writes the retrieval benchmark artifacts."""

    queries, qrels = build_eval_dataset(
        articles,
        chunks=chunks,
        settings=settings,
        total_queries=total_queries,
    )
    save_eval_dataset(queries, qrels, settings=settings)
    return queries, qrels


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load a line-delimited JSON file into memory, returning an empty list when absent."""

    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
