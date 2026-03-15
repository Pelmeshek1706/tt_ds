from __future__ import annotations

import re
import time
from datetime import UTC, date, datetime
from functools import cached_property, lru_cache

import pandas as pd
from haystack import Document
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from qdrant_client.http import models

from src.common.qdrant import meta_payload_field
from src.common.settings import Settings, get_settings
from src.common.utils import normalize_whitespace
from src.data.build_documents import build_article_documents, build_chunk_documents
from src.indexing.build_qdrant_index import create_document_store
from src.indexing.sync_metadata import fetch_documents_by_doc_ids
from src.observability.tracing import annotate_current_run, current_trace_info, traceable_operation
from src.retrieval.bm25_index import BM25Config, BM25Index
from src.retrieval.haystack_pipelines import RetrievalPipelines
from src.retrieval.lexical import tokenize_for_bm25
from src.retrieval.query_router import route_search_mode
from src.retrieval.ranking import limit_documents_per_parent, limit_hits_per_parent
from src.retrieval.schemas import SearchHit, SearchRequest, SearchResponse


def _first_sentence(text: str, *, limit: int = 320) -> str:
    cleaned = normalize_whitespace(text)
    if len(cleaned) <= limit:
        return cleaned
    return f"{cleaned[: limit - 3].rstrip()}..."


def _build_filters(
    request: SearchRequest,
    *,
    search_text: str | None = None,
) -> models.Filter | None:
    must: list[models.Condition] = []

    if request.category is not None:
        if isinstance(request.category, int) or str(request.category).isdigit():
            must.append(
                    models.FieldCondition(
                    key=meta_payload_field("category"),
                    match=models.MatchValue(value=int(request.category)),
                )
            )
        else:
            must.append(
                    models.FieldCondition(
                    key=meta_payload_field("category_unclean"),
                    match=models.MatchValue(value=str(request.category)),
                )
            )

    if request.keywords:
        must.append(
            models.FieldCondition(
                key=meta_payload_field("keywords"),
                match=models.MatchAny(any=request.keywords),
            )
        )

    if request.parent_doc_ids:
        must.append(
            models.FieldCondition(
                key=meta_payload_field("parent_doc_id"),
                match=models.MatchAny(any=request.parent_doc_ids),
            )
        )

    if request.date_from is not None or request.date_to is not None:
        gte = (
            int(datetime.combine(request.date_from, datetime.min.time(), tzinfo=UTC).timestamp())
            if request.date_from
            else None
        )
        lte = (
            int(datetime.combine(request.date_to, datetime.max.time(), tzinfo=UTC).timestamp())
            if request.date_to
            else None
        )
        must.append(
            models.FieldCondition(
                key=meta_payload_field("date_ts"),
                range=models.Range(
                    gte=gte,
                    lte=lte,
                ),
            )
        )

    if search_text:
        if search_text.startswith('"') and search_text.endswith('"'):
            must.append(
                    models.FieldCondition(
                    key=meta_payload_field("search_text"),
                    match=models.MatchPhrase(phrase=search_text.strip('"')),
                )
            )
        else:
            must.append(
                    models.FieldCondition(
                    key=meta_payload_field("search_text"),
                    match=models.MatchText(text=search_text),
                )
            )

    return models.Filter(must=must) if must else None


def _extract_doc_key(document: Document) -> str:
    return str(document.meta.get("doc_id", document.id))


def _parent_key(document: Document) -> str:
    return str(document.meta.get("parent_doc_id") or document.meta.get("doc_id") or document.id)


class RetrievalService:
    """Facade that exposes all retrieval modes and normalizes their outputs to API schemas."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @cached_property
    def use_sparse_embeddings(self) -> bool:
        return bool(self.settings.enable_hybrid and self.settings.sparse_model)

    @cached_property
    def article_store(self) -> QdrantDocumentStore:
        return create_document_store(
            collection_name=self.settings.qdrant_collection_articles,
            settings=self.settings,
            use_sparse_embeddings=self.use_sparse_embeddings,
        )

    @cached_property
    def chunk_store(self) -> QdrantDocumentStore | None:
        if not self.settings.enable_chunks:
            return None
        return create_document_store(
            collection_name=self.settings.qdrant_collection_chunks,
            settings=self.settings,
            use_sparse_embeddings=self.use_sparse_embeddings,
        )

    @cached_property
    def article_pipelines(self) -> RetrievalPipelines:
        return RetrievalPipelines(self.article_store, settings=self.settings)

    @cached_property
    def chunk_pipelines(self) -> RetrievalPipelines | None:
        if not self.chunk_store:
            return None
        return RetrievalPipelines(self.chunk_store, settings=self.settings)

    @cached_property
    def article_corpus_documents(self) -> list[Document]:
        if not self.settings.processed_articles_path.exists():
            raise RuntimeError("Processed article dataset is missing. Run scripts/prepare_dataset.py first.")
        dataframe = pd.read_parquet(self.settings.processed_articles_path)
        return build_article_documents(dataframe)

    @cached_property
    def chunk_corpus_documents(self) -> list[Document]:
        if not self.settings.enable_chunks:
            return []
        if not self.settings.processed_chunks_path.exists():
            raise RuntimeError("Processed chunk dataset is missing. Run scripts/prepare_dataset.py first.")
        dataframe = pd.read_parquet(self.settings.processed_chunks_path)
        return build_chunk_documents(dataframe)

    @cached_property
    def article_bm25_index(self) -> BM25Index:
        return BM25Index(
            self.article_corpus_documents,
            config=BM25Config(
                title_weight=self.settings.bm25_title_weight,
                body_weight=self.settings.bm25_body_weight,
                k1=self.settings.bm25_k1,
                b=self.settings.bm25_b,
            ),
        )

    @cached_property
    def chunk_bm25_index(self) -> BM25Index | None:
        if not self.settings.enable_chunks:
            return None
        return BM25Index(
            self.chunk_corpus_documents,
            config=BM25Config(
                title_weight=self.settings.bm25_title_weight,
                body_weight=self.settings.bm25_body_weight,
                k1=self.settings.bm25_k1,
                b=self.settings.bm25_b,
            ),
        )

    def _target_top_k(self, request: SearchRequest) -> int:
        return max(request.top_k or self.settings.top_k_retrieval, self.settings.top_k_rerank)

    def _candidate_top_k(self, request: SearchRequest, *, use_chunks: bool = False) -> int:
        default_depth = self.settings.chunk_candidate_top_k if use_chunks else self.settings.article_candidate_top_k
        return max(request.candidate_top_k or default_depth, self._target_top_k(request))

    def _request_filters(self, request: SearchRequest) -> dict[str, object]:
        return {
            "category": request.category,
            "keywords": request.keywords,
            "date_from": request.date_from,
            "date_to": request.date_to,
            "parent_doc_ids": request.parent_doc_ids,
        }

    def _rerank_documents(
        self,
        query: str,
        documents: list[Document],
        *,
        use_chunks: bool,
        top_k: int,
    ) -> list[Document]:
        if not documents:
            return []
        pipelines = self.chunk_pipelines if use_chunks else self.article_pipelines
        if pipelines is None:
            return documents[:top_k]
        return pipelines.dense.get_component("ranker").run(
            query=query,
            documents=documents,
            top_k=top_k,
        )["documents"]

    def _resolve_multi_hop_stage_modes(self, request: SearchRequest) -> tuple[str, str]:
        if request.mode in {"bm25", "dense", "hybrid", "keyword"}:
            stage_mode = "bm25" if request.mode == "keyword" else request.mode
            return stage_mode, stage_mode

        if request.query_type == "keyword":
            return "bm25", "bm25"
        if request.query_type in {"semantic", "metadata_aware"}:
            semantic_mode = "hybrid" if self.use_sparse_embeddings else "dense"
            return semantic_mode, semantic_mode

        if request.category is not None or request.date_from is not None or request.date_to is not None:
            semantic_mode = "hybrid" if self.use_sparse_embeddings else "dense"
            return semantic_mode, semantic_mode

        token_count = len(tokenize_for_bm25(request.query))
        if request.keywords or token_count <= 4:
            return "bm25", "bm25"

        semantic_mode = "hybrid" if self.use_sparse_embeddings else "dense"
        return semantic_mode, semantic_mode

    def _run_bm25(self, request: SearchRequest, *, use_chunks: bool = False) -> list[Document]:
        index = self.chunk_bm25_index if use_chunks else self.article_bm25_index
        if index is None:
            return []
        top_k = max(request.candidate_top_k or 0, self._target_top_k(request))
        return index.search(
            tokenize_for_bm25(request.query),
            top_k=top_k,
            filters=self._request_filters(request),
        )

    def _run_dense(self, request: SearchRequest, *, use_chunks: bool = False) -> list[Document]:
        pipeline = self.chunk_pipelines.dense if use_chunks and self.chunk_pipelines else self.article_pipelines.dense
        filters = _build_filters(request)
        top_k = self._target_top_k(request)
        candidate_top_k = self._candidate_top_k(request, use_chunks=use_chunks)
        result = pipeline.run(
            {
                "query_embedder": {"text": request.query},
                "retriever": {"filters": filters, "top_k": candidate_top_k},
                "ranker": {"query": request.query, "top_k": top_k},
            }
        )
        return result["ranker"]["documents"]

    def _run_sparse(self, request: SearchRequest, *, use_chunks: bool = False) -> list[Document]:
        pipelines = self.chunk_pipelines if use_chunks else self.article_pipelines
        if not pipelines or pipelines.sparse is None:
            return self._run_dense(request, use_chunks=use_chunks)
        filters = _build_filters(request)
        top_k = self._target_top_k(request)
        candidate_top_k = self._candidate_top_k(request, use_chunks=use_chunks)
        result = pipelines.sparse.run(
            {
                "query_sparse_embedder": {"text": request.query},
                "retriever": {"filters": filters, "top_k": candidate_top_k},
                "ranker": {"query": request.query, "top_k": top_k},
            }
        )
        return result["ranker"]["documents"]

    def _run_hybrid(self, request: SearchRequest, *, use_chunks: bool = False) -> list[Document]:
        pipelines = self.chunk_pipelines if use_chunks else self.article_pipelines
        if not pipelines or pipelines.hybrid is None:
            return self._run_dense(request, use_chunks=use_chunks)
        filters = _build_filters(request)
        top_k = self._target_top_k(request)
        candidate_top_k = self._candidate_top_k(request, use_chunks=use_chunks)
        result = pipelines.hybrid.run(
            {
                "query_embedder": {"text": request.query},
                "query_sparse_embedder": {"text": request.query},
                "retriever": {"filters": filters, "top_k": candidate_top_k},
                "ranker": {"query": request.query, "top_k": top_k},
            }
        )
        return result["ranker"]["documents"]

    def _run_keyword(self, request: SearchRequest, *, use_chunks: bool = False) -> list[Document]:
        if self.use_sparse_embeddings:
            return self._run_sparse(request, use_chunks=use_chunks)

        keyword_request = request.model_copy(
            update={
                "keywords": request.keywords
                or [
                    token
                    for token in re.findall(r"\w+", request.query)
                    if len(token) > 2
                ][:6],
            }
        )
        filters = _build_filters(keyword_request, search_text=request.query)
        pipeline = self.chunk_pipelines.dense if use_chunks and self.chunk_pipelines else self.article_pipelines.dense
        top_k = self._target_top_k(request)
        candidate_top_k = self._candidate_top_k(request, use_chunks=use_chunks)
        result = pipeline.run(
            {
                "query_embedder": {"text": request.query},
                "retriever": {"filters": filters, "top_k": candidate_top_k},
                "ranker": {"query": request.query, "top_k": top_k},
            }
        )
        return result["ranker"]["documents"]

    def _run_multi_hop(self, request: SearchRequest) -> list[Document]:
        article_mode, chunk_mode = self._resolve_multi_hop_stage_modes(request)
        article_request = request.model_copy(
            update={
                "mode": article_mode,
                "top_k": self.settings.multi_hop_article_top_k,
                "candidate_top_k": self.settings.article_candidate_top_k,
                "use_chunks": False,
                "parent_doc_ids": [],
                "max_hits_per_parent": None,
            }
        )
        article_documents = self._rerank_documents(
            request.query,
            self._run_mode_documents(article_request, mode=article_mode, use_chunks=False),
            use_chunks=False,
            top_k=self.settings.multi_hop_article_top_k,
        )

        parent_ranks = {
            _extract_doc_key(document): rank
            for rank, document in enumerate(article_documents[: self.settings.multi_hop_article_top_k], start=1)
        }
        if not parent_ranks:
            return []

        chunk_request = request.model_copy(
            update={
                "mode": chunk_mode,
                "top_k": self.settings.multi_hop_chunk_pool_limit,
                "candidate_top_k": self.settings.chunk_candidate_top_k,
                "use_chunks": True,
                "parent_doc_ids": list(parent_ranks),
                "max_hits_per_parent": self.settings.multi_hop_candidate_chunks_per_parent,
            }
        )
        chunk_documents = self._run_mode_documents(chunk_request, mode=chunk_mode, use_chunks=True)
        chunk_documents = limit_documents_per_parent(
            chunk_documents,
            max_per_parent=self.settings.multi_hop_candidate_chunks_per_parent,
            top_k=self.settings.multi_hop_chunk_pool_limit,
        )
        reranked_chunks = self._rerank_documents(
            request.query,
            chunk_documents,
            use_chunks=True,
            top_k=self.settings.multi_hop_chunk_pool_limit,
        )
        reranked_chunks = limit_documents_per_parent(
            reranked_chunks,
            max_per_parent=self.settings.multi_hop_final_chunks_per_parent,
            top_k=self.settings.multi_hop_chunk_pool_limit,
        )

        fused_documents: list[Document] = []
        for chunk_rank, document in enumerate(reranked_chunks, start=1):
            parent_rank = parent_ranks.get(_parent_key(document))
            if parent_rank is None:
                continue
            fused_score = (1.0 / (self.settings.multi_hop_fusion_k + chunk_rank)) + (
                1.0 / (self.settings.multi_hop_fusion_k + parent_rank)
            )
            fused_document = Document.from_dict(document.to_dict(flatten=False))
            fused_document.score = fused_score
            fused_documents.append(fused_document)

        fused_documents.sort(key=lambda item: float(item.score or 0.0), reverse=True)
        return fused_documents[: self._target_top_k(request)]

    def _run_mode_documents(self, request: SearchRequest, *, mode: str, use_chunks: bool = False) -> list[Document]:
        if mode == "bm25":
            return self._run_bm25(request, use_chunks=use_chunks)
        if mode == "dense":
            return self._run_dense(request, use_chunks=use_chunks)
        if mode == "hybrid":
            return self._run_hybrid(request, use_chunks=use_chunks)
        if mode == "keyword":
            return self._run_keyword(request, use_chunks=use_chunks)
        if mode == "chunk":
            return self._run_dense(request, use_chunks=True)
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    def _documents_to_hits(self, documents: list[Document]) -> list[SearchHit]:
        hits: list[SearchHit] = []
        for rank, document in enumerate(documents, start=1):
            meta = document.meta or {}
            hits.append(
                SearchHit(
                    doc_id=str(meta.get("doc_id", document.id)),
                    score=float(document.score or 0.0),
                    rank=rank,
                    title=str(meta.get("title", "")),
                    summary=str(meta.get("summary", "")),
                    snippet=_first_sentence(document.content or str(meta.get("summary", ""))),
                    url=meta.get("url"),
                    category=meta.get("category"),
                    category_unclean=meta.get("category_unclean"),
                    date=meta.get("date"),
                    parent_doc_id=meta.get("parent_doc_id"),
                    metadata={
                        "record_id": document.id,
                        "source_domain": meta.get("source_domain"),
                        "keywords": meta.get("keywords"),
                        "unit": meta.get("unit"),
                    },
                )
            )
        return hits

    def get_documents_by_doc_id(self, doc_ids: list[str]) -> list[Document]:
        return fetch_documents_by_doc_ids(self.article_store, doc_ids)

    def rerank_by_doc_ids(self, *, query: str, doc_ids: list[str], top_k: int | None = None) -> SearchResponse:
        started_at = time.perf_counter()
        documents = self.get_documents_by_doc_id(doc_ids)
        reranked = self.article_pipelines.dense.get_component("ranker").run(
            query=query,
            documents=documents,
            top_k=top_k or self.settings.top_k_rerank,
        )["documents"]
        hits = self._documents_to_hits(reranked)
        trace_info = current_trace_info()
        return SearchResponse(
            query=query,
            mode_requested="dense",
            mode_used="dense",
            total_hits=len(hits),
            took_ms=(time.perf_counter() - started_at) * 1000,
            hits=hits,
            trace_id=trace_info["trace_id"],
            trace_url=trace_info["trace_url"],
        )

    @traceable_operation(name="retrieval.search", run_type="retriever")
    def search(self, request: SearchRequest) -> SearchResponse:
        """Execute the requested retrieval mode, apply routing when needed, and return ranked hits."""

        started_at = time.perf_counter()
        mode = route_search_mode(request, settings=self.settings)

        if mode == "bm25":
            hits = self._documents_to_hits(self._run_bm25(request))
        elif mode == "dense":
            hits = self._documents_to_hits(self._run_dense(request))
        elif mode == "hybrid":
            hits = self._documents_to_hits(self._run_hybrid(request))
        elif mode == "keyword":
            hits = self._documents_to_hits(self._run_keyword(request))
        elif mode == "chunk":
            documents = self._run_dense(request, use_chunks=True)
            hits = self._documents_to_hits(documents)
            hits = limit_hits_per_parent(
                hits,
                max_per_parent=request.max_hits_per_parent or self.settings.multi_hop_final_chunks_per_parent,
                top_k=self._target_top_k(request),
            )
        elif mode == "multi_hop":
            hits = self._documents_to_hits(self._run_multi_hop(request))
        else:
            hits = self._documents_to_hits(self._run_dense(request))

        trace_info = current_trace_info()
        annotate_current_run(
            metadata={"mode": mode, "result_count": len(hits)},
            outputs={"doc_ids": [hit.doc_id for hit in hits]},
        )

        response = SearchResponse(
            query=request.query,
            mode_requested=request.mode,
            mode_used=mode,
            total_hits=len(hits),
            took_ms=(time.perf_counter() - started_at) * 1000,
            hits=hits,
            trace_id=trace_info["trace_id"],
            trace_url=trace_info["trace_url"],
            debug={
                "filters_requested": bool(
                    request.category
                    or request.keywords
                    or request.parent_doc_ids
                    or request.date_from
                    or request.date_to
                )
            }
            if request.return_debug
            else {},
        )
        annotate_current_run(
            metadata={"request": request.model_dump(mode="json")},
            outputs={"response": response.model_dump(mode="json")},
        )
        return response

    def search_keyword(self, query: str, *, top_k: int | None = None) -> SearchResponse:
        """Run the lexical baseline for explicit keyword queries."""

        return self.search(SearchRequest(query=query, mode="bm25", top_k=top_k, query_type="keyword"))

    def search_bm25(self, query: str, *, top_k: int | None = None) -> SearchResponse:
        """Run the BM25 lexical baseline without additional routing hints."""

        return self.search(SearchRequest(query=query, mode="bm25", top_k=top_k))

    def search_hybrid(self, query: str, *, top_k: int | None = None) -> SearchResponse:
        """Run the sparse+dense hybrid article retriever."""

        return self.search(SearchRequest(query=query, mode="hybrid", top_k=top_k))

    def search_with_filters(
        self,
        *,
        query: str,
        category: str | int | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
        top_k: int | None = None,
    ) -> SearchResponse:
        """Run metadata-aware retrieval with explicit category/date filters."""

        parsed_request = SearchRequest(
            query=query,
            mode="dense" if not self.use_sparse_embeddings else "hybrid",
            category=category,
            date_from=date.fromisoformat(date_from) if date_from else None,
            date_to=date.fromisoformat(date_to) if date_to else None,
            top_k=top_k,
            query_type="metadata_aware",
        )
        return self.search(parsed_request)

    def search_multi_hop(self, query: str, *, top_k: int | None = None) -> SearchResponse:
        """Run the document-first multi-hop retrieval path."""

        return self.search(SearchRequest(query=query, mode="multi_hop", top_k=top_k, query_type="multi_hop"))


@lru_cache(maxsize=1)
def get_retrieval_service() -> RetrievalService:
    """Return a cached retrieval service configured from environment settings."""

    return RetrievalService(settings=get_settings())
