from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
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

    embedding_model: str = "intfloat/multilingual-e5-large"
    sparse_model: str | None = None
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    article_embed_prefix: str = "passage: "
    query_embed_prefix: str = "query: "

    lmstudio_base_url: str = "http://localhost:1234/v1"
    lmstudio_api_key: str = "lm-studio"
    agent_model: str = "qwen2.5-1.5b-instruct"
    agent_temperature: float = 0.0
    agent_max_steps: int = 6

    langfuse_enabled: bool = False
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_host: str | None = None
    langfuse_project: str = "czech-news-retrieval"

    top_k_retrieval: int = 20
    top_k_rerank: int = 5
    enable_hybrid: bool = False
    enable_chunks: bool = True
    default_eval_queries: int = 160
    chunk_size_words: int = 380
    chunk_overlap_words: int = 60

    app_name: str = Field(default="news-retrieval-agent")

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
    settings = Settings()
    settings.ensure_directories()
    return settings
