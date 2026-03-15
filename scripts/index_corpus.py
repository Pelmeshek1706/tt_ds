from __future__ import annotations

import pandas as pd
import typer

from src.common.logging import setup_logging
from src.common.settings import get_settings
from src.data.build_documents import build_article_documents, build_chunk_documents
from src.indexing.build_qdrant_index import create_document_store
from src.indexing.embed_documents import index_documents

app = typer.Typer(add_completion=False)


@app.command()
def main(index_chunks: bool = True) -> None:
    """Embed processed corpora and upsert article/chunk collections into Qdrant."""

    settings = get_settings()
    setup_logging(settings.log_level)

    articles = pd.read_parquet(settings.processed_articles_path)
    article_docs = build_article_documents(articles)
    article_store = create_document_store(
        collection_name=settings.qdrant_collection_articles,
        settings=settings,
        use_sparse_embeddings=bool(settings.enable_hybrid and settings.sparse_model),
    )
    index_documents(
        article_docs,
        document_store=article_store,
        settings=settings,
        use_sparse_embeddings=bool(settings.enable_hybrid and settings.sparse_model),
    )

    if index_chunks and settings.enable_chunks and settings.processed_chunks_path.exists():
        chunks = pd.read_parquet(settings.processed_chunks_path)
        chunk_docs = build_chunk_documents(chunks)
        chunk_store = create_document_store(
            collection_name=settings.qdrant_collection_chunks,
            settings=settings,
            use_sparse_embeddings=bool(settings.enable_hybrid and settings.sparse_model),
        )
        index_documents(
            chunk_docs,
            document_store=chunk_store,
            settings=settings,
            use_sparse_embeddings=bool(settings.enable_hybrid and settings.sparse_model),
        )


if __name__ == "__main__":
    app()
