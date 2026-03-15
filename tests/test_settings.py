from __future__ import annotations

from src.common.settings import DEFAULT_SPARSE_MODEL, Settings


def test_langsmith_tags_accept_csv_string() -> None:
    settings = Settings(
        LANGSMITH_TAGS="local,haystack,qdrant",
    )

    assert settings.langsmith_tags == ["local", "haystack", "qdrant"]


def test_blank_sparse_model_uses_default() -> None:
    settings = Settings(
        SPARSE_MODEL="",
    )

    assert settings.sparse_model == DEFAULT_SPARSE_MODEL
