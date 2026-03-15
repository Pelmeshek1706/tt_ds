from __future__ import annotations

from collections import Counter

import pandas as pd

from src.data.build_chunks import build_chunks_frame
from src.eval.build_qrels import build_eval_dataset


def _article_row(
    index: int,
    *,
    title: str,
    summary: str,
    body: str,
    keywords: list[str],
    category_unclean: str,
    category: int,
    date: str,
) -> dict[str, object]:
    return {
        "doc_id": f"doc-{index}",
        "url": f"https://example.com/{index}",
        "title": title,
        "summary": summary,
        "body": body,
        "full_text": f"{title}\n\n{summary}\n\n{body}",
        "search_text": f"{title}\n\n{summary}\n\n{body}",
        "headline": title,
        "brief": summary,
        "content": body,
        "keywords": keywords,
        "category": category,
        "category_unclean": category_unclean,
        "date": date,
        "date_ts": int(pd.Timestamp(date).timestamp()),
        "source_domain": "example.com",
        "server": 1,
        "authors": ["Reporter"],
        "author_count": 1,
        "word_count": len(body.split()),
        "keyword_count": len(keywords),
        "unit": "article",
    }


def _sample_articles() -> pd.DataFrame:
    return pd.DataFrame(
        [
            _article_row(
                1,
                title="Inflace v Praze zrychluje",
                summary="Ekonomove resi prudky rust inflace v Praze.",
                body="Inflace Praha ekonomika trh energie inflace Praha ekonomika trh.",
                keywords=["inflace", "Praha", "ekonomika"],
                category_unclean="Ekonomika",
                category=1,
                date="2024-01-05T00:00:00+00:00",
            ),
            _article_row(
                2,
                title="Praha a dalsi rust inflace",
                summary="Rust inflace v Praze ovlivnuje domaci trh.",
                body="Praha trh inflace ekonomika domaci trh a rust cen.",
                keywords=["Praha", "trh", "inflace"],
                category_unclean="Ekonomika",
                category=1,
                date="2024-01-18T00:00:00+00:00",
            ),
            _article_row(
                3,
                title="Ekonomika sleduje ceny energii",
                summary="Ceny energii meni ekonomiku a rozpocty v Praze.",
                body="Ekonomika energie Praha rozpocet ceny energie ekonomika Praha.",
                keywords=["energie", "Praha", "ekonomika"],
                category_unclean="Ekonomika",
                category=1,
                date="2024-01-27T00:00:00+00:00",
            ),
            _article_row(
                4,
                title="Brnensky festival otevre nove sceny",
                summary="Festival v Brne privita dalsi umelce a premiery.",
                body="Festival Brno kultura scena umelci premiery festival Brno kultura.",
                keywords=["festival", "Brno", "kultura"],
                category_unclean="Kultura",
                category=2,
                date="2024-02-03T00:00:00+00:00",
            ),
            _article_row(
                5,
                title="Festival v Brne laka umelce",
                summary="Kulturni festival v Brne rozsiruje program a hosty.",
                body="Kultura Brno festival hoste scena kultura Brno festival program.",
                keywords=["festival", "umelci", "Brno"],
                category_unclean="Kultura",
                category=2,
                date="2024-02-14T00:00:00+00:00",
            ),
            _article_row(
                6,
                title="Brno chysta dalsi kulturni festival",
                summary="Dalsi festival prinese do Brna nove premiery a koncerty.",
                body="Brno festival kultura koncerty premiery kultura festival Brno.",
                keywords=["Brno", "festival", "premiery"],
                category_unclean="Kultura",
                category=2,
                date="2024-02-26T00:00:00+00:00",
            ),
            _article_row(
                7,
                title="Slavia po derby znovu vede ligu",
                summary="Fotbaliste Slavie zvladli dalsi ligovy duel v Praze.",
                body="Slavia fotbal Praha liga derby Slavia fotbal Praha liga.",
                keywords=["Slavia", "fotbal", "Praha"],
                category_unclean="Sport",
                category=3,
                date="2024-03-02T00:00:00+00:00",
            ),
            _article_row(
                8,
                title="Praha resi dalsi zapas Slavie",
                summary="Dalsi fotbalovy zapas Slavie zvedl zajem fanousku v Praze.",
                body="Praha Slavia fotbal fanousci liga Praha Slavia fotbal duel.",
                keywords=["Slavia", "Praha", "liga"],
                category_unclean="Sport",
                category=3,
                date="2024-03-11T00:00:00+00:00",
            ),
            _article_row(
                9,
                title="Fotbal a Slavia po dalsim duelu",
                summary="Slavia po dalsim fotbalovem duelu resi sestavu a ligu.",
                body="Fotbal Slavia liga sestava Praha fotbal Slavia liga.",
                keywords=["fotbal", "Slavia", "liga"],
                category_unclean="Sport",
                category=3,
                date="2024-03-21T00:00:00+00:00",
            ),
            _article_row(
                10,
                title="Ukrajina znovu resi sankce",
                summary="Sankce a Ukrajina dominuji dalsimu jednani v Evrope.",
                body="Ukrajina sankce Evropa jednani Ukrajina sankce Evropa politika.",
                keywords=["Ukrajina", "sankce", "Evropa"],
                category_unclean="Zahraničí",
                category=4,
                date="2024-04-04T00:00:00+00:00",
            ),
            _article_row(
                11,
                title="Evropa probira dalsi sankce proti Rusku",
                summary="Dalsi kolo sankci propojuje Evropu a Ukrajinu.",
                body="Evropa sankce Rusko Ukrajina Evropa sankce politika Ukrajina.",
                keywords=["Evropa", "sankce", "Ukrajina"],
                category_unclean="Zahraničí",
                category=4,
                date="2024-04-16T00:00:00+00:00",
            ),
            _article_row(
                12,
                title="Ukrajina a evropske sankce v dalsim kole",
                summary="Evropsti politici opet resi sankce a podporu Ukrajiny.",
                body="Ukrajina Evropa sankce podpora Ukrajina Evropa sankce jednani.",
                keywords=["Ukrajina", "Evropa", "sankce"],
                category_unclean="Zahraničí",
                category=4,
                date="2024-04-25T00:00:00+00:00",
            ),
        ]
    )


def test_build_eval_dataset_balances_tracks_and_emits_chunk_qrels() -> None:
    articles = _sample_articles()
    chunks = build_chunks_frame(articles)

    queries, qrels = build_eval_dataset(articles, chunks=chunks, total_queries=8)

    assert len(queries) == 8
    assert len(qrels) == 8
    assert Counter(query["track"] for query in queries) == {"A": 2, "B": 2, "C": 2, "D": 2}

    queries_by_id = {query["query_id"]: query for query in queries}
    d_queries = [query for query in queries if query["track"] == "D"]
    assert all(query["retrieval_level"] == "chunk" for query in d_queries)

    for qrel in qrels:
        query = queries_by_id[qrel["query_id"]]
        if query["track"] == "D":
            assert len(qrel["gold_chunk_ids"]) == len(qrel["gold_doc_ids"]) == 2
            assert set(qrel["chunk_parent_map"].values()) == set(qrel["gold_doc_ids"])


def test_track_b_queries_are_semantic_not_summary_copies() -> None:
    articles = _sample_articles()
    chunks = build_chunks_frame(articles)

    queries, _ = build_eval_dataset(articles, chunks=chunks, total_queries=8)
    article_by_id = {str(row["doc_id"]): row for _, row in articles.iterrows()}

    for query in [item for item in queries if item["track"] == "B"]:
        source_summary = article_by_id[query["metadata"]["doc_id"]]["summary"]
        assert "Ktery clanek popisuje tuto udalost" not in query["text"]
        assert source_summary not in query["text"]
