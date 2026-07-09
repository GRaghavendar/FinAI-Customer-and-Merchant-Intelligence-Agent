"""Model scoring helpers used by API, dashboard, and agent tools."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.modeling import MERCHANT_RISK_FEATURES
from finai_agent.utils import read_pickle, read_table


def _score_weighted(df: pd.DataFrame, model: dict[str, Any]) -> np.ndarray:
    score = np.zeros(len(df), dtype=float)
    weights = model.get("weights", {})
    stats = model.get("feature_stats", {})
    total_weight = max(sum(abs(weight) for weight in weights.values()), 1e-12)
    for feature, weight in weights.items():
        values = pd.to_numeric(df.get(feature, 0), errors="coerce").fillna(0.0)
        min_value = stats.get(feature, {}).get("min", float(values.min()))
        max_value = stats.get(feature, {}).get("max", float(values.max()))
        if np.isclose(max_value, min_value):
            normalized = np.zeros(len(values))
        else:
            normalized = (values - min_value) / (max_value - min_value)
        score += weight * normalized
    return np.clip(score / total_weight, 0, 1)


def score_merchant_features(features: pd.DataFrame, paths: ProjectPaths = DEFAULT_PATHS) -> pd.DataFrame:
    model = read_pickle(paths.models / "merchant_risk_model.pkl")
    for feature in MERCHANT_RISK_FEATURES:
        if feature not in features:
            features[feature] = 0
    if model.get("estimator") is not None:
        scores = model["estimator"].predict_proba(features[MERCHANT_RISK_FEATURES].fillna(0))[:, 1]
    else:
        scores = _score_weighted(features, model)
    output = features.copy()
    output["merchant_risk_score"] = scores.round(4)
    output["merchant_risk_band"] = pd.cut(scores, bins=[-0.01, 0.33, 0.66, 1.01], labels=["low", "medium", "high"]).astype(str)
    return output


def score_single_merchant(merchant_id: str, paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    features = read_table(paths.gold / "merchant_risk_features.parquet")
    row = features[features["merchant_id"] == merchant_id]
    if row.empty:
        return {"merchant_id": merchant_id, "found": False, "message": "Merchant ID not found in synthetic gold features."}
    scored = score_merchant_features(row.copy(), paths).iloc[0].to_dict()
    scored["found"] = True
    return scored
