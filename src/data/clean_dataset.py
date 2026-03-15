from __future__ import annotations

from urllib.parse import urlparse

import pandas as pd

from src.common.utils import (
    datetime_to_iso,
    datetime_to_timestamp,
    ensure_list,
    join_text_fields,
    normalize_whitespace,
    parse_datetime,
    stable_hash,
)

LEAKAGE_COLUMNS = {
    "system_prompt",
    "user_prompt",
}

DROP_COLUMNS = {
    "__index_level_0__",
    "__index_level_1__",
}


def _safe_domain(url: str | None) -> str | None:
    if not url:
        return None
    parsed = urlparse(url)
    return parsed.netloc or None


def _build_doc_id(row: pd.Series) -> str:
    if row.get("url"):
        return stable_hash([str(row["url"])], prefix="doc-")
    return stable_hash(
        [
            str(row.get("headline", "")),
            str(row.get("brief", "")),
            str(row.get("date", "")),
        ],
        prefix="doc-",
    )


def _build_summary(row: pd.Series) -> str:
    brief = normalize_whitespace(row.get("brief"))
    if brief:
        return brief

    content = normalize_whitespace(row.get("content"))
    if not content:
        return ""
    sentences = content.split(". ")
    return ". ".join(sentences[:2]).strip()


def clean_articles_frame(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Normalize raw dataset rows into canonical article records for indexing and eval."""

    working = dataframe.copy()

    for column in LEAKAGE_COLUMNS | DROP_COLUMNS:
        if column in working.columns:
            working = working.drop(columns=column)

    working["headline"] = working.get("headline", "").map(normalize_whitespace)
    working["brief"] = working.get("brief", "").map(normalize_whitespace)
    working["content"] = working.get("content", "").map(normalize_whitespace)
    working["keywords"] = working.get("keywords").map(ensure_list)
    working["authors"] = working.get("authors").map(ensure_list)
    working["category_unclean"] = working.get("category_unclean", "").map(normalize_whitespace)
    working["date_dt"] = working.get("date").map(parse_datetime)
    working["date"] = working["date_dt"].map(datetime_to_iso)
    working["date_ts"] = working["date_dt"].map(datetime_to_timestamp)
    working["title"] = working["headline"]
    working["summary"] = working.apply(_build_summary, axis=1)
    working["body"] = working["content"]
    working["full_text"] = working.apply(
        lambda row: join_text_fields(row["title"], row["summary"], row["body"]),
        axis=1,
    )
    working["source_domain"] = working.get("url").map(_safe_domain)
    working["doc_id"] = working.apply(_build_doc_id, axis=1)
    working["search_text"] = working["full_text"]
    working["word_count"] = working["full_text"].map(lambda value: len(value.split()))
    working["keyword_count"] = working["keywords"].map(len)
    working["author_count"] = working["authors"].map(len)
    working["unit"] = "article"

    cleaned = working[
        [
            "doc_id",
            "url",
            "title",
            "summary",
            "body",
            "full_text",
            "search_text",
            "headline",
            "brief",
            "content",
            "keywords",
            "category",
            "category_unclean",
            "date",
            "date_ts",
            "source_domain",
            "server",
            "authors",
            "author_count",
            "word_count",
            "keyword_count",
            "unit",
        ]
    ].copy()

    cleaned = cleaned[cleaned["full_text"].str.len() > 0]
    cleaned = cleaned.drop_duplicates(subset=["doc_id"]).reset_index(drop=True)
    return cleaned
