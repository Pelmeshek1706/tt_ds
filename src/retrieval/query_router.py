from __future__ import annotations

from src.common.settings import Settings, get_settings
from src.common.utils import tokenize_keywords
from src.retrieval.schemas import SearchMode, SearchRequest

MULTI_HOP_MARKERS = (" vs ", " versus ", " porovnej ", " srovnej ", " mezi ", " a ")


def is_multi_hop_query(query: str) -> bool:
    lowered = f" {query.lower()} "
    return any(marker in lowered for marker in MULTI_HOP_MARKERS)


def route_search_mode(
    request: SearchRequest,
    *,
    settings: Settings | None = None,
) -> SearchMode:
    settings = settings or get_settings()
    if request.mode != "auto":
        return request.mode

    if request.use_chunks:
        return "chunk"

    if is_multi_hop_query(request.query):
        return "multi_hop"

    if request.category is not None or request.date_from is not None or request.date_to is not None:
        return "hybrid" if settings.enable_hybrid and settings.sparse_model else "dense"

    token_count = len(tokenize_keywords(request.query))
    if request.keywords or '"' in request.query or token_count >= 8:
        if settings.enable_hybrid and settings.sparse_model:
            return "hybrid"
        return "keyword"

    return "dense"
