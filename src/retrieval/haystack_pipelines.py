from __future__ import annotations

from functools import cached_property

from haystack import Pipeline
from haystack.components.embedders import (
    SentenceTransformersSparseTextEmbedder,
    SentenceTransformersTextEmbedder,
)
from haystack.components.rankers import SentenceTransformersSimilarityRanker
from haystack_integrations.components.retrievers.qdrant import (
    QdrantEmbeddingRetriever,
    QdrantHybridRetriever,
    QdrantSparseEmbeddingRetriever,
)
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore

from src.common.settings import Settings, get_settings


def _build_ranker(settings: Settings) -> SentenceTransformersSimilarityRanker:
    ranker = SentenceTransformersSimilarityRanker(
        model=settings.reranker_model,
        top_k=settings.top_k_rerank,
        batch_size=4,
    )
    ranker.warm_up()
    return ranker


class RetrievalPipelines:
    """Lazily constructed Haystack pipelines for dense, sparse, and hybrid retrieval."""

    def __init__(self, document_store: QdrantDocumentStore, *, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.document_store = document_store

    @cached_property
    def dense(self) -> Pipeline:
        """Dense retrieve-then-rerank pipeline over a Qdrant collection."""

        pipeline = Pipeline()
        embedder = SentenceTransformersTextEmbedder(
            model=self.settings.embedding_model,
            prefix=self.settings.query_embed_prefix,
            normalize_embeddings=True,
        )
        embedder.warm_up()

        retriever = QdrantEmbeddingRetriever(
            document_store=self.document_store,
            top_k=self.settings.top_k_retrieval,
        )
        ranker = _build_ranker(self.settings)

        pipeline.add_component("query_embedder", embedder)
        pipeline.add_component("retriever", retriever)
        pipeline.add_component("ranker", ranker)
        pipeline.connect("query_embedder.embedding", "retriever.query_embedding")
        pipeline.connect("retriever.documents", "ranker.documents")
        return pipeline

    @cached_property
    def sparse(self) -> Pipeline | None:
        """Sparse retrieve-then-rerank pipeline when a sparse encoder is configured."""

        if not self.settings.sparse_model:
            return None

        pipeline = Pipeline()
        embedder = SentenceTransformersSparseTextEmbedder(
            model=self.settings.sparse_model,
            trust_remote_code=self.settings.sparse_trust_remote_code,
        )
        embedder.warm_up()

        retriever = QdrantSparseEmbeddingRetriever(
            document_store=self.document_store,
            top_k=self.settings.top_k_retrieval,
        )
        ranker = _build_ranker(self.settings)

        pipeline.add_component("query_sparse_embedder", embedder)
        pipeline.add_component("retriever", retriever)
        pipeline.add_component("ranker", ranker)
        pipeline.connect("query_sparse_embedder.sparse_embedding", "retriever.query_sparse_embedding")
        pipeline.connect("retriever.documents", "ranker.documents")
        return pipeline

    @cached_property
    def hybrid(self) -> Pipeline | None:
        """Hybrid dense+sparse retrieve-then-rerank pipeline backed by Qdrant fusion."""

        if not self.settings.sparse_model:
            return None

        pipeline = Pipeline()
        dense_embedder = SentenceTransformersTextEmbedder(
            model=self.settings.embedding_model,
            prefix=self.settings.query_embed_prefix,
            normalize_embeddings=True,
        )
        sparse_embedder = SentenceTransformersSparseTextEmbedder(
            model=self.settings.sparse_model,
            trust_remote_code=self.settings.sparse_trust_remote_code,
        )
        dense_embedder.warm_up()
        sparse_embedder.warm_up()

        retriever = QdrantHybridRetriever(
            document_store=self.document_store,
            top_k=self.settings.top_k_retrieval,
        )
        ranker = _build_ranker(self.settings)

        pipeline.add_component("query_embedder", dense_embedder)
        pipeline.add_component("query_sparse_embedder", sparse_embedder)
        pipeline.add_component("retriever", retriever)
        pipeline.add_component("ranker", ranker)
        pipeline.connect("query_embedder.embedding", "retriever.query_embedding")
        pipeline.connect("query_sparse_embedder.sparse_embedding", "retriever.query_sparse_embedding")
        pipeline.connect("retriever.documents", "ranker.documents")
        return pipeline
