from __future__ import annotations

import typer

from src.common.logging import setup_logging
from src.common.settings import get_settings
from src.data.build_chunks import build_chunks_frame
from src.data.clean_dataset import clean_articles_frame
from src.data.load_dataset import load_source_dataframe, persist_raw_dataset
from src.eval.build_qrels import build_and_save_eval_dataset

app = typer.Typer(add_completion=False)


@app.command()
def main(limit: int | None = None, total_queries: int | None = None) -> None:
    """Build processed article/chunk corpora and regenerate the benchmark artifacts."""

    settings = get_settings()
    setup_logging(settings.log_level)

    raw = load_source_dataframe(settings=settings, limit=limit)
    persist_raw_dataset(raw, settings=settings)

    articles = clean_articles_frame(raw)
    articles.to_parquet(settings.processed_articles_path, index=False)

    chunks = build_chunks_frame(articles, settings=settings)
    chunks.to_parquet(settings.processed_chunks_path, index=False)

    build_and_save_eval_dataset(
        articles,
        chunks=chunks,
        settings=settings,
        total_queries=total_queries,
    )


if __name__ == "__main__":
    app()
