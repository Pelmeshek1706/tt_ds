from __future__ import annotations

from functools import cached_property

from haystack import Document
from haystack.components.rankers import SentenceTransformersSimilarityRanker

from src.common.settings import Settings, get_settings


class RerankerService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @cached_property
    def component(self) -> SentenceTransformersSimilarityRanker:
        component = SentenceTransformersSimilarityRanker(
            model=self.settings.reranker_model,
            top_k=self.settings.top_k_rerank,
        )
        component.warm_up()
        return component

    def rerank(self, *, query: str, documents: list[Document], top_k: int | None = None) -> list[Document]:
        if not documents:
            return []
        result = self.component.run(query=query, documents=documents, top_k=top_k or self.settings.top_k_rerank)
        return result["documents"]
