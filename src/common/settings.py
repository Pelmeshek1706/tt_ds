from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any

import yaml
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

DEFAULT_SPARSE_MODEL = "opensearch-project/opensearch-neural-sparse-encoding-multilingual-v1"


class Settings(BaseSettings):
    """Central application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_env: str = "dev"
    log_level: str = "INFO"
    data_dir: Path = Path("data")
    config_dir: Path = Path("configs")

    hf_dataset: str = "simecek/czech_news"
    hf_dataset_split: str = "train"
    hf_dataset_revision: str = "main"

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_location: str | None = None
    qdrant_collection_articles: str = "czech-news-articles"
    qdrant_collection_chunks: str = "czech-news-chunks"
    qdrant_recreate_collections: bool = False
    qdrant_prefer_grpc: bool = False

    embedding_model: str = "intfloat/multilingual-e5-small"
    sparse_model: str | None = DEFAULT_SPARSE_MODEL
    sparse_trust_remote_code: bool = True
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    article_embed_prefix: str = "passage: "
    query_embed_prefix: str = "query: "
    bm25_title_weight: float = 2.5
    bm25_body_weight: float = 1.0
    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    lmstudio_base_url: str = "http://localhost:1234/v1"
    lmstudio_api_key: str = "lm-studio"
    agent_model: str = "qwen2.5-1.5b-instruct"
    agent_temperature: float = 0.0
    agent_max_steps: int = 6

    langsmith_tracing: bool = False
    langsmith_endpoint: str | None = None
    langsmith_api_key: str | None = None
    langsmith_workspace_id: str | None = None
    langsmith_project: str = "czech-news-retrieval"
    langsmith_tags: Annotated[list[str], NoDecode] = Field(default_factory=list)

    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    enable_hybrid: bool = True
    enable_chunks: bool = True
    default_eval_queries: int = 96
    article_candidate_top_k: int = 50
    chunk_candidate_top_k: int = 100
    multi_hop_article_top_k: int = 24
    multi_hop_chunk_pool_limit: int = 120
    multi_hop_candidate_chunks_per_parent: int = 3
    multi_hop_final_chunks_per_parent: int = 1
    multi_hop_fusion_k: int = 60
    chunk_size_words: int = 380
    chunk_overlap_words: int = 60

    app_name: str = Field(default="news-retrieval-agent")

    @field_validator("langsmith_tags", mode="before")
    @classmethod
    def _normalize_langsmith_tags(cls, value: object) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [item.strip() for item in value.split(",") if item.strip()]
        if isinstance(value, list):
            return [str(item).strip() for item in value if str(item).strip()]
        return [str(value).strip()]

    @field_validator("sparse_model", mode="before")
    @classmethod
    def _normalize_sparse_model(cls, value: object) -> str:
        normalized = str(value or "").strip()
        return normalized or DEFAULT_SPARSE_MODEL

    @property
    def raw_dataset_path(self) -> Path:
        return self.data_dir / "raw" / "czech_news_raw.parquet"

    @property
    def processed_articles_path(self) -> Path:
        return self.data_dir / "processed" / "articles.parquet"

    @property
    def processed_chunks_path(self) -> Path:
        return self.data_dir / "processed" / "chunks.parquet"

    @property
    def eval_queries_path(self) -> Path:
        return self.data_dir / "eval" / "queries.jsonl"

    @property
    def eval_qrels_path(self) -> Path:
        return self.data_dir / "eval" / "qrels.jsonl"

    @property
    def eval_results_dir(self) -> Path:
        return self.data_dir / "eval" / "reports"

    @property
    def qdrant_location_or_url(self) -> str:
        return self.qdrant_location or self.qdrant_url

    def ensure_directories(self) -> None:
        for path in (
            self.data_dir / "raw",
            self.data_dir / "interim",
            self.data_dir / "processed",
            self.data_dir / "eval",
            self.eval_results_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)

    def load_yaml_config(self, file_name: str) -> dict[str, Any]:
        config_path = self.config_dir / file_name
        if not config_path.exists():
            return {}
        with config_path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if not isinstance(data, dict):
            raise TypeError(f"Expected mapping in {config_path}, got {type(data)!r}")
        return data


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached settings object and ensure required directories exist."""

    settings = Settings()
    settings.ensure_directories()
    return settings
