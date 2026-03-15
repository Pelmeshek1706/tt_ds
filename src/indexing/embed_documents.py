from __future__ import annotations

from haystack import Document, Pipeline
from haystack.components.embedders import (
    SentenceTransformersDocumentEmbedder,
    SentenceTransformersSparseDocumentEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.writers import DocumentWriter
from haystack.document_stores.types import DuplicatePolicy
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from src.common.settings import Settings, get_settings


def infer_embedding_dim(*, settings: Settings | None = None) -> int:
    """Probe the dense embedding model once to infer the target vector dimensionality."""

    settings = settings or get_settings()
    probe = SentenceTransformersTextEmbedder(
        model=settings.embedding_model,
        prefix=settings.query_embed_prefix,
        normalize_embeddings=True,
        progress_bar=False,
    )
    probe.warm_up()
    result = probe.run("dimension probe")
    return len(result["embedding"])


def build_indexing_pipeline(
    *,
    document_store: QdrantDocumentStore,
    settings: Settings | None = None,
    use_sparse_embeddings: bool = False,
) -> Pipeline:
    """Build the Haystack indexing pipeline that embeds and writes documents to Qdrant."""

    settings = settings or get_settings()
    pipeline = Pipeline()

    dense_embedder = SentenceTransformersDocumentEmbedder(
        model=settings.embedding_model,
        prefix=settings.article_embed_prefix,
        normalize_embeddings=True,
    )
    writer = DocumentWriter(document_store=document_store, policy=DuplicatePolicy.OVERWRITE)

    pipeline.add_component("dense_embedder", dense_embedder)

    if use_sparse_embeddings and settings.sparse_model:
        sparse_embedder = SentenceTransformersSparseDocumentEmbedder(
            model=settings.sparse_model,
            trust_remote_code=settings.sparse_trust_remote_code,
        )
        pipeline.add_component("sparse_embedder", sparse_embedder)
        pipeline.add_component("writer", writer)
        pipeline.connect("dense_embedder.documents", "sparse_embedder.documents")
        pipeline.connect("sparse_embedder.documents", "writer.documents")
    else:
        pipeline.add_component("writer", writer)
        pipeline.connect("dense_embedder.documents", "writer.documents")

    return pipeline


def index_documents(
    documents: list[Document],
    *,
    document_store: QdrantDocumentStore,
    settings: Settings | None = None,
    use_sparse_embeddings: bool = False,
) -> int:
    """Embed the supplied documents and upsert them into the configured Qdrant store."""

    settings = settings or get_settings()
    pipeline = build_indexing_pipeline(
        document_store=document_store,
        settings=settings,
        use_sparse_embeddings=use_sparse_embeddings,
    )

    dense_embedder = pipeline.get_component("dense_embedder")
    dense_embedder.warm_up()
    if use_sparse_embeddings and settings.sparse_model:
        sparse_embedder = pipeline.get_component("sparse_embedder")
        sparse_embedder.warm_up()

    pipeline.run({"dense_embedder": {"documents": documents}})
    return len(documents)
