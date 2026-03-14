from __future__ import annotations

from src.common.settings import Settings


def test_langsmith_tags_accept_csv_string() -> None:
    settings = Settings(
        LANGSMITH_TAGS="local,haystack,qdrant",
    )

    assert settings.langsmith_tags == ["local", "haystack", "qdrant"]
