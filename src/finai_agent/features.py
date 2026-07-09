"""Convenience feature-loading helpers."""

from __future__ import annotations

import pandas as pd

from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.utils import read_table


def load_gold_table(name: str, paths: ProjectPaths = DEFAULT_PATHS) -> pd.DataFrame:
    return read_table(paths.gold / f"{name}.parquet")


def load_merchant_risk_features(paths: ProjectPaths = DEFAULT_PATHS) -> pd.DataFrame:
    return load_gold_table("merchant_risk_features", paths)


def load_customer_engagement_features(paths: ProjectPaths = DEFAULT_PATHS) -> pd.DataFrame:
    return load_gold_table("customer_engagement_features", paths)
