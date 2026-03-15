from __future__ import annotations

from src.common.settings import Settings, get_settings
from src.retrieval.lexical import normalize_text, tokenize_for_bm25
from src.retrieval.schemas import SearchMode, SearchRequest

MULTI_HOP_HINTS = (
    "srovnej",
    "porovnej",
    "shrň",
    "shrn",
    "liší",
    "lisi",
    "doplňuje",
    "doplnuje",
    "v čase",
    "v case",
    "dohromady",
)


def _best_semantic_mode(settings: Settings) -> SearchMode:
    return "hybrid" if settings.enable_hybrid and settings.sparse_model else "dense"


def is_multi_hop_query(query: str) -> bool:
    """Detect compare/summarize-style queries that likely need multi-document evidence."""

    normalized_query = normalize_text(query)
    return any(hint in normalized_query for hint in MULTI_HOP_HINTS)


def route_search_mode(
    request: SearchRequest,
    *,
    settings: Settings | None = None,
) -> SearchMode:
    """Map an incoming request to the most suitable retrieval mode for the query shape."""

    settings = settings or get_settings()
    if request.mode != "auto":
        return request.mode

    if request.query_type == "keyword":
        return "bm25"
    if request.query_type in {"semantic", "metadata_aware"}:
        return _best_semantic_mode(settings)
    if request.query_type == "multi_hop":
        return "multi_hop"

    if is_multi_hop_query(request.query):
        return "multi_hop"

    if request.use_chunks:
        return "chunk"

    if request.category is not None or request.date_from is not None or request.date_to is not None:
        return _best_semantic_mode(settings)

    token_count = len(tokenize_for_bm25(request.query))
    if request.keywords or '"' in request.query:
        return "bm25"
    if token_count <= 4 and "?" not in request.query:
        return "bm25"

    return _best_semantic_mode(settings)
