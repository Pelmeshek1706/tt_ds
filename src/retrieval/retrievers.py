from __future__ import annotations

import re
import time
from datetime import UTC, date, datetime
from functools import cached_property, lru_cache

from haystack import Document
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from qdrant_client.http import models

from src.common.settings import Settings, get_settings
from src.common.utils import normalize_whitespace
from src.indexing.build_qdrant_index import create_document_store
from src.indexing.sync_metadata import fetch_documents_by_doc_ids
from src.observability.tracing import annotate_current_run, current_trace_info, traceable_operation
from src.retrieval.haystack_pipelines import RetrievalPipelines
from src.retrieval.query_router import route_search_mode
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
                    key="category",
                    match=models.MatchValue(value=int(request.category)),
                )
            )
        else:
            must.append(
                models.FieldCondition(
                    key="category_unclean",
                    match=models.MatchValue(value=str(request.category)),
                )
            )

    if request.keywords:
        must.append(
            models.FieldCondition(
                key="keywords",
                match=models.MatchAny(any=request.keywords),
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
                key="date_ts",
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
                    key="search_text",
                    match=models.MatchPhrase(phrase=search_text.strip('"')),
                )
            )
        else:
            must.append(
                models.FieldCondition(
                    key="search_text",
                    match=models.MatchText(text=search_text),
                )
            )

    return models.Filter(must=must) if must else None


def _extract_doc_key(document: Document) -> str:
    return str(document.meta.get("doc_id", document.id))


class RetrievalService:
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

    def _run_dense(self, request: SearchRequest, *, use_chunks: bool = False) -> list[Document]:
        pipeline = self.chunk_pipelines.dense if use_chunks and self.chunk_pipelines else self.article_pipelines.dense
        filters = _build_filters(request)
        top_k = max(request.top_k or self.settings.top_k_retrieval, self.settings.top_k_rerank)
        result = pipeline.run(
            {
                "query_embedder": {"text": request.query},
                "retriever": {"filters": filters, "top_k": max(top_k * 3, top_k)},
                "ranker": {"query": request.query, "top_k": top_k},
            }
        )
        return result["ranker"]["documents"]

    def _run_sparse(self, request: SearchRequest, *, use_chunks: bool = False) -> list[Document]:
        pipelines = self.chunk_pipelines if use_chunks else self.article_pipelines
        if not pipelines or pipelines.sparse is None:
            return self._run_dense(request, use_chunks=use_chunks)
        filters = _build_filters(request)
        top_k = max(request.top_k or self.settings.top_k_retrieval, self.settings.top_k_rerank)
        result = pipelines.sparse.run(
            {
                "query_sparse_embedder": {"text": request.query},
                "retriever": {"filters": filters, "top_k": max(top_k * 3, top_k)},
                "ranker": {"query": request.query, "top_k": top_k},
            }
        )
        return result["ranker"]["documents"]

    def _run_hybrid(self, request: SearchRequest, *, use_chunks: bool = False) -> list[Document]:
        pipelines = self.chunk_pipelines if use_chunks else self.article_pipelines
        if not pipelines or pipelines.hybrid is None:
            return self._run_dense(request, use_chunks=use_chunks)
        filters = _build_filters(request)
        top_k = max(request.top_k or self.settings.top_k_retrieval, self.settings.top_k_rerank)
        result = pipelines.hybrid.run(
            {
                "query_embedder": {"text": request.query},
                "query_sparse_embedder": {"text": request.query},
                "retriever": {"filters": filters, "top_k": max(top_k * 3, top_k)},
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
        top_k = max(request.top_k or self.settings.top_k_retrieval, self.settings.top_k_rerank)
        result = pipeline.run(
            {
                "query_embedder": {"text": request.query},
                "retriever": {"filters": filters, "top_k": max(top_k * 3, top_k)},
                "ranker": {"query": request.query, "top_k": top_k},
            }
        )
        return result["ranker"]["documents"]

    def _run_multi_hop(self, request: SearchRequest) -> list[Document]:
        subqueries = [
            normalize_whitespace(part)
            for part in re.split(r"\b(?:vs|versus|porovnej|srovnej|mezi)\b", request.query, flags=re.IGNORECASE)
            if normalize_whitespace(part)
        ]
        if not subqueries:
            subqueries = [request.query]

        collected: dict[str, Document] = {}
        for part in [request.query, *subqueries]:
            partial_request = request.model_copy(update={"query": part, "mode": "dense"})
            candidate_documents = (
                self._run_hybrid(partial_request)
                if self.use_sparse_embeddings
                else self._run_dense(partial_request)
            )
            for document in candidate_documents:
                collected.setdefault(_extract_doc_key(document), document)

        documents = list(collected.values())
        return self.article_pipelines.dense.get_component("ranker").run(
            query=request.query,
            documents=documents,
            top_k=request.top_k or self.settings.top_k_rerank,
        )["documents"]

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
        started_at = time.perf_counter()
        mode = route_search_mode(request, settings=self.settings)

        if mode == "dense":
            documents = self._run_dense(request)
        elif mode == "hybrid":
            documents = self._run_hybrid(request)
        elif mode == "keyword":
            documents = self._run_keyword(request)
        elif mode == "chunk":
            documents = self._run_dense(request, use_chunks=True)
        elif mode == "multi_hop":
            documents = self._run_multi_hop(request)
        else:
            documents = self._run_dense(request)

        hits = self._documents_to_hits(documents)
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
        return self.search(SearchRequest(query=query, mode="keyword", top_k=top_k))

    def search_hybrid(self, query: str, *, top_k: int | None = None) -> SearchResponse:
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
        parsed_request = SearchRequest(
            query=query,
            mode="dense" if not self.use_sparse_embeddings else "hybrid",
            category=category,
            date_from=date.fromisoformat(date_from) if date_from else None,
            date_to=date.fromisoformat(date_to) if date_to else None,
            top_k=top_k,
        )
        return self.search(parsed_request)

    def search_multi_hop(self, query: str, *, top_k: int | None = None) -> SearchResponse:
        return self.search(SearchRequest(query=query, mode="multi_hop", top_k=top_k))


@lru_cache(maxsize=1)
def get_retrieval_service() -> RetrievalService:
    return RetrievalService(settings=get_settings())
