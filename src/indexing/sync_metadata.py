from __future__ import annotations

from haystack import Document
from haystack_integrations.document_stores.qdrant import QdrantDocumentStore
from qdrant_client.http import models

from src.common.qdrant import meta_payload_field


def fetch_documents_by_doc_ids(
    document_store: QdrantDocumentStore,
    doc_ids: list[str],
) -> list[Document]:
    if not doc_ids:
        return []
    filters = models.Filter(
        must=[
            models.FieldCondition(
                key=meta_payload_field("doc_id"),
                match=models.MatchAny(any=doc_ids),
            )
        ]
    )
    documents = document_store.filter_documents(filters=filters)
    order = {doc_id: idx for idx, doc_id in enumerate(doc_ids)}
    return sorted(documents, key=lambda document: order.get(document.meta.get("doc_id", document.id), 0))
