from __future__ import annotations

import logging

import pandas as pd
from datasets import Dataset, load_dataset

from src.common.settings import Settings, get_settings

LOGGER = logging.getLogger(__name__)


def load_source_dataset(
    *,
    settings: Settings | None = None,
    split: str | None = None,
    limit: int | None = None,
) -> Dataset:
    """Load the configured Hugging Face dataset split with an optional row cap."""

    settings = settings or get_settings()
    dataset = load_dataset(
        settings.hf_dataset,
        split=split or settings.hf_dataset_split,
        revision=settings.hf_dataset_revision,
    )
    if limit is not None:
        dataset = dataset.select(range(min(limit, len(dataset))))
    LOGGER.info("Loaded %s rows from %s", len(dataset), settings.hf_dataset)
    return dataset


def load_source_dataframe(
    *,
    settings: Settings | None = None,
    split: str | None = None,
    limit: int | None = None,
) -> pd.DataFrame:
    """Materialize the configured dataset split as a pandas DataFrame."""

    dataset = load_source_dataset(settings=settings, split=split, limit=limit)
    dataframe = dataset.to_pandas()
    return dataframe


def persist_raw_dataset(
    dataframe: pd.DataFrame,
    *,
    settings: Settings | None = None,
) -> None:
    """Persist the raw dataset snapshot before normalization for reproducibility."""

    settings = settings or get_settings()
    dataframe.to_parquet(settings.raw_dataset_path, index=False)
    LOGGER.info("Saved raw dataset to %s", settings.raw_dataset_path)
