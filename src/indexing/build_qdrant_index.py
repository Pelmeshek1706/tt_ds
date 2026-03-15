from __future__ import annotations

from functools import lru_cache

from haystack.utils import Secret
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from qdrant_client.http import models

from src.common.qdrant import meta_payload_field
from src.common.settings import Settings, get_settings
from src.indexing.embed_documents import infer_embedding_dim


def build_payload_indexes() -> list[dict[str, object]]:
    """Return Qdrant payload indexes required for filtering and text matching."""

    return [
        {
            "field_name": meta_payload_field("doc_id"),
            "field_schema": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
        },
        {
            "field_name": meta_payload_field("category"),
            "field_schema": models.IntegerIndexParams(
                type=models.IntegerIndexType.INTEGER,
                lookup=True,
                range=True,
            ),
        },
        {
            "field_name": meta_payload_field("category_unclean"),
            "field_schema": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
        },
        {
            "field_name": meta_payload_field("keywords"),
            "field_schema": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
        },
        {
            "field_name": meta_payload_field("date_ts"),
            "field_schema": models.IntegerIndexParams(
                type=models.IntegerIndexType.INTEGER,
                lookup=True,
                range=True,
            ),
        },
        {
            "field_name": meta_payload_field("source_domain"),
            "field_schema": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
        },
        {
            "field_name": meta_payload_field("search_text"),
            "field_schema": models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.MULTILINGUAL,
                min_token_len=2,
                lowercase=True,
            ),
        },
        {
            "field_name": meta_payload_field("parent_doc_id"),
            "field_schema": models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD),
        },
    ]


def create_document_store(
    *,
    collection_name: str,
    settings: Settings | None = None,
    use_sparse_embeddings: bool = False,
    recreate_index: bool | None = None,
) -> QdrantDocumentStore:
    """Create a Qdrant document store configured for the current dense/sparse setup."""

    settings = settings or get_settings()
    embedding_dim = infer_embedding_dim(settings=settings)
    api_key = Secret.from_token(settings.qdrant_api_key) if settings.qdrant_api_key else None
    recreate = settings.qdrant_recreate_collections if recreate_index is None else recreate_index

    kwargs: dict[str, object] = {
        "index": collection_name,
        "embedding_dim": embedding_dim,
        "api_key": api_key,
        "prefer_grpc": settings.qdrant_prefer_grpc,
        "use_sparse_embeddings": use_sparse_embeddings,
        "sparse_idf": use_sparse_embeddings,
        "recreate_index": recreate,
        "payload_fields_to_index": build_payload_indexes(),
        "progress_bar": True,
    }

    if settings.qdrant_location:
        kwargs["location"] = settings.qdrant_location
    else:
        kwargs["url"] = settings.qdrant_url

    return QdrantDocumentStore(**kwargs)


@lru_cache(maxsize=4)
def get_article_store(*, use_sparse_embeddings: bool = False) -> QdrantDocumentStore:
    """Return a cached document store for the article collection."""

    settings = get_settings()
    return create_document_store(
        collection_name=settings.qdrant_collection_articles,
        settings=settings,
        use_sparse_embeddings=use_sparse_embeddings,
    )


@lru_cache(maxsize=4)
def get_chunk_store(*, use_sparse_embeddings: bool = False) -> QdrantDocumentStore:
    """Return a cached document store for the chunk collection."""

    settings = get_settings()
    return create_document_store(
        collection_name=settings.qdrant_collection_chunks,
        settings=settings,
        use_sparse_embeddings=use_sparse_embeddings,
    )
