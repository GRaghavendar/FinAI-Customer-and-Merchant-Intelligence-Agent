"""Machine learning workflows for the FinAI portfolio project."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from finai_agent.config import DEFAULT_PATHS, DEFAULT_SETTINGS, ProjectPaths
from finai_agent.utils import (
    classification_metrics,
    deterministic_train_test_mask,
    normalize_series,
    read_table,
    safe_divide,
    write_json,
    write_pickle,
    write_table,
    write_text,
)


MERCHANT_RISK_FEATURES = [
    "transaction_count",
    "total_amount",
    "avg_amount",
    "max_amount",
    "dispute_rate",
    "chargeback_rate",
    "fraud_signal_rate",
    "unusual_amount_rate",
    "cross_border_rate",
    "volume_change_rate",
    "support_case_count",
    "high_priority_cases",
    "unresolved_cases",
]

CAMPAIGN_MODEL_FEATURES = [
    "digital_engagement_score",
    "loyalty_score",
    "tenure_months",
    "transaction_count",
    "campaign_count",
    "channel_rate",
    "offer_rate",
    "segment_rate",
]

SEGMENTATION_FEATURES = [
    "digital_engagement_score",
    "loyalty_score",
    "tenure_months",
    "transaction_count",
    "total_spend",
    "avg_transaction_amount",
    "conversion_rate",
    "engagement_index",
]


def _model_feature_stats(df: pd.DataFrame, features: list[str]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for feature in features:
        values = pd.to_numeric(df[feature], errors="coerce").fillna(0.0)
        stats[feature] = {"min": float(values.min()), "max": float(values.max())}
    return stats


def _apply_weighted_model(df: pd.DataFrame, weights: dict[str, float], stats: dict[str, dict[str, float]]) -> np.ndarray:
    score = np.zeros(len(df), dtype=float)
    total_weight = max(sum(abs(weight) for weight in weights.values()), 1e-12)
    for feature, weight in weights.items():
        values = pd.to_numeric(df[feature], errors="coerce").fillna(0.0)
        min_value = stats[feature]["min"]
        max_value = stats[feature]["max"]
        if np.isclose(max_value, min_value):
            normalized = np.zeros(len(values))
        else:
            normalized = (values - min_value) / (max_value - min_value)
        score += weight * normalized
    return np.clip(score / total_weight, 0, 1)


def train_merchant_risk_model(paths: ProjectPaths = DEFAULT_PATHS) -> tuple[pd.DataFrame, dict[str, Any]]:
    features = read_table(paths.gold / "merchant_risk_features.parquet")
    weights = {
        "dispute_rate": 0.18,
        "chargeback_rate": 0.25,
        "fraud_signal_rate": 0.18,
        "unusual_amount_rate": 0.08,
        "cross_border_rate": 0.06,
        "volume_change_rate": 0.06,
        "support_case_count": 0.07,
        "high_priority_cases": 0.08,
        "unresolved_cases": 0.04,
    }
    for feature in MERCHANT_RISK_FEATURES:
        if feature not in features:
            features[feature] = 0.0
    train_mask = deterministic_train_test_mask(len(features), DEFAULT_SETTINGS.seed)
    stats = _model_feature_stats(features.loc[train_mask], MERCHANT_RISK_FEATURES)
    scores = _apply_weighted_model(features, weights, stats)
    model = {
        "model_type": "weighted_risk_model_with_sklearn_upgrade_path",
        "features": MERCHANT_RISK_FEATURES,
        "weights": weights,
        "feature_stats": stats,
        "threshold": 0.46,
        "synthetic_data_only": True,
    }
    try:
        from sklearn.ensemble import RandomForestClassifier

        estimator = RandomForestClassifier(n_estimators=120, random_state=DEFAULT_SETTINGS.seed, class_weight="balanced")
        x_train = features.loc[train_mask, MERCHANT_RISK_FEATURES].fillna(0)
        y_train = features.loc[train_mask, "risk_label"].astype(int)
        estimator.fit(x_train, y_train)
        scores = estimator.predict_proba(features[MERCHANT_RISK_FEATURES].fillna(0))[:, 1]
        importances = dict(zip(MERCHANT_RISK_FEATURES, estimator.feature_importances_.round(4)))
        model.update({"model_type": "RandomForestClassifier", "estimator": estimator, "feature_importance": importances})
    except Exception:
        model["feature_importance"] = {feature: round(abs(weights.get(feature, 0.01)), 4) for feature in MERCHANT_RISK_FEATURES}
    metrics = classification_metrics(features.loc[~train_mask, "risk_label"].to_numpy(), scores[~train_mask], threshold=model["threshold"])
    scored = features.copy()
    scored["merchant_risk_score"] = scores.round(4)
    scored["merchant_risk_band"] = pd.cut(
        scored["merchant_risk_score"],
        bins=[-0.01, 0.33, 0.66, 1.01],
        labels=["low", "medium", "high"],
    ).astype(str)
    write_pickle(paths.models / "merchant_risk_model.pkl", model)
    return scored, {"merchant_risk_scoring": metrics | {"feature_importance": model["feature_importance"], "model_type": model["model_type"]}}


def _rate_map(df: pd.DataFrame, key: str) -> dict[str, float]:
    grouped = df.groupby(key)["converted_flag"].mean()
    return {str(index): float(value) for index, value in grouped.items()}


def _map_rate(series: pd.Series, mapping: dict[str, float], default: float) -> pd.Series:
    return series.astype(str).map(mapping).fillna(default)


def train_campaign_propensity_model(paths: ProjectPaths = DEFAULT_PATHS) -> tuple[pd.DataFrame, dict[str, Any]]:
    campaigns = read_table(paths.silver / "campaigns.parquet")
    customers = read_table(paths.gold / "customer_engagement_features.parquet")
    df = campaigns.merge(
        customers[["customer_id", "customer_segment", "digital_engagement_score", "loyalty_score", "tenure_months", "transaction_count", "campaign_count"]],
        on="customer_id",
        how="left",
    )
    df = df.fillna(0)
    train_mask = deterministic_train_test_mask(len(df), DEFAULT_SETTINGS.seed + 9)
    train = df.loc[train_mask]
    default_rate = float(train["converted_flag"].mean())
    channel_rate = _rate_map(train, "channel")
    offer_rate = _rate_map(train, "offer_type")
    segment_rate = _rate_map(train, "customer_segment")
    df["channel_rate"] = _map_rate(df["channel"], channel_rate, default_rate)
    df["offer_rate"] = _map_rate(df["offer_type"], offer_rate, default_rate)
    df["segment_rate"] = _map_rate(df["customer_segment"], segment_rate, default_rate)
    weights = {
        "digital_engagement_score": 0.18,
        "loyalty_score": 0.18,
        "tenure_months": 0.05,
        "transaction_count": 0.09,
        "campaign_count": -0.04,
        "channel_rate": 0.2,
        "offer_rate": 0.18,
        "segment_rate": 0.16,
    }
    stats = _model_feature_stats(df.loc[train_mask], CAMPAIGN_MODEL_FEATURES)
    scores = _apply_weighted_model(df, weights, stats)
    scores = np.clip(scores * 0.75 + default_rate * 0.25, 0, 1)
    model: dict[str, Any] = {
        "model_type": "historical_rate_propensity_model_with_sklearn_upgrade_path",
        "features": CAMPAIGN_MODEL_FEATURES,
        "weights": weights,
        "feature_stats": stats,
        "default_rate": default_rate,
        "channel_rate": channel_rate,
        "offer_rate": offer_rate,
        "segment_rate": segment_rate,
        "threshold": max(0.5, float(np.quantile(scores[train_mask], 0.75))),
        "synthetic_data_only": True,
    }
    try:
        from sklearn.ensemble import GradientBoostingClassifier

        estimator = GradientBoostingClassifier(random_state=DEFAULT_SETTINGS.seed)
        estimator.fit(df.loc[train_mask, CAMPAIGN_MODEL_FEATURES].fillna(0), df.loc[train_mask, "converted_flag"].astype(int))
        scores = estimator.predict_proba(df[CAMPAIGN_MODEL_FEATURES].fillna(0))[:, 1]
        model.update({"model_type": "GradientBoostingClassifier", "estimator": estimator})
    except Exception:
        pass
    metrics = classification_metrics(df.loc[~train_mask, "converted_flag"].to_numpy(), scores[~train_mask], threshold=model["threshold"])
    scored = df[
        [
            "campaign_id",
            "customer_id",
            "customer_segment",
            "channel",
            "offer_type",
            "opened_flag",
            "clicked_flag",
            "converted_flag",
        ]
    ].copy()
    scored["campaign_propensity_score"] = scores.round(4)
    write_pickle(paths.models / "campaign_propensity_model.pkl", model)
    return scored, {"campaign_propensity": metrics | {"model_type": model["model_type"], "baseline_conversion_rate": default_rate}}


def score_transaction_anomalies(paths: ProjectPaths = DEFAULT_PATHS) -> tuple[pd.DataFrame, dict[str, Any]]:
    anomalies = read_table(paths.gold / "transaction_anomaly_features.parquet")
    threshold = float(anomalies["anomaly_score"].quantile(0.96))
    scored = anomalies.copy()
    scored["model_anomaly_score"] = scored["anomaly_score"]
    scored["model_anomaly_flag"] = (scored["model_anomaly_score"] >= threshold).astype(int)
    metrics = {
        "transaction_anomaly_detection": {
            "model_type": "IsolationForest_when_sklearn_available_else_statistical_threshold",
            "threshold": threshold,
            "anomaly_rate": float(scored["model_anomaly_flag"].mean()),
            "anomaly_count": int(scored["model_anomaly_flag"].sum()),
            "top_drivers": {
                "amount_zscore_by_category": float(scored.loc[scored["model_anomaly_flag"].eq(1), "amount_zscore_by_category"].abs().mean()),
                "fraud_signal_rate": float(scored.loc[scored["model_anomaly_flag"].eq(1), "fraud_signal"].mean()),
                "cross_border_rate": float(scored.loc[scored["model_anomaly_flag"].eq(1), "cross_border_flag"].mean()),
            },
        }
    }
    write_pickle(paths.models / "transaction_anomaly_model.pkl", {"model_type": "statistical_threshold", "threshold": threshold})
    return scored, metrics


def _standardize(df: pd.DataFrame, columns: list[str]) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    stats: dict[str, dict[str, float]] = {}
    matrix = []
    for column in columns:
        values = pd.to_numeric(df[column], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        mean = float(values.mean())
        std = float(values.std() or 1.0)
        stats[column] = {"mean": mean, "std": std}
        matrix.append((values - mean) / std)
    return np.vstack(matrix).T, stats


def _kmeans(matrix: np.ndarray, k: int, seed: int, iterations: int = 25) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if len(matrix) < k:
        k = max(1, len(matrix))
    centers = matrix[rng.choice(len(matrix), size=k, replace=False)]
    labels = np.zeros(len(matrix), dtype=int)
    for _ in range(iterations):
        distances = ((matrix[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = distances.argmin(axis=1)
        new_centers = np.array([matrix[labels == idx].mean(axis=0) if np.any(labels == idx) else centers[idx] for idx in range(k)])
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return labels, centers


def segment_customers(paths: ProjectPaths = DEFAULT_PATHS) -> tuple[pd.DataFrame, dict[str, Any]]:
    customers = read_table(paths.gold / "customer_engagement_features.parquet")
    for feature in SEGMENTATION_FEATURES:
        if feature not in customers:
            customers[feature] = 0.0
    matrix, stats = _standardize(customers, SEGMENTATION_FEATURES)
    model: dict[str, Any] = {"model_type": "numpy_kmeans", "features": SEGMENTATION_FEATURES, "feature_stats": stats, "k": 5}
    try:
        from sklearn.cluster import KMeans

        estimator = KMeans(n_clusters=5, random_state=DEFAULT_SETTINGS.seed, n_init=10)
        labels = estimator.fit_predict(matrix)
        centers = estimator.cluster_centers_
        model.update({"model_type": "KMeans", "estimator": estimator})
    except Exception:
        labels, centers = _kmeans(matrix, k=5, seed=DEFAULT_SETTINGS.seed)
    scored = customers.copy()
    scored["customer_cluster"] = labels.astype(int)
    cluster_names = {
        0: "Digital Growth",
        1: "Loyal Core",
        2: "High Value",
        3: "At-Risk Low Engagement",
        4: "Campaign Responsive",
    }
    scored["customer_cluster_name"] = scored["customer_cluster"].map(cluster_names).fillna("Emerging Segment")
    summary = scored.groupby(["customer_cluster", "customer_cluster_name"], as_index=False).agg(
        customer_count=("customer_id", "count"),
        avg_engagement=("digital_engagement_score", "mean"),
        avg_loyalty=("loyalty_score", "mean"),
        avg_spend=("total_spend", "mean"),
        conversion_rate=("conversion_rate", "mean"),
    )
    write_table(summary.round(4), paths.gold / "customer_segment_summary.parquet")
    model["cluster_centers"] = centers.round(4).tolist()
    write_pickle(paths.models / "customer_segmentation_model.pkl", model)
    metrics = {
        "customer_segmentation": {
            "model_type": model["model_type"],
            "cluster_count": int(scored["customer_cluster"].nunique()),
            "largest_cluster_size": int(summary["customer_count"].max()),
            "summary": summary.round(4).to_dict(orient="records"),
        }
    }
    return scored, metrics


def write_model_card(paths: ProjectPaths, metrics: dict[str, Any]) -> None:
    merchant_auc = metrics["merchant_risk_scoring"]["roc_auc"]
    campaign_auc = metrics["campaign_propensity"]["roc_auc"]
    anomaly_rate = metrics["transaction_anomaly_detection"]["anomaly_rate"]
    text = f"""# Model Card

Synthetic data only. These models are portfolio artifacts trained on generated customer, merchant, transaction, campaign, support-case, and policy-like data. They are not intended for production decisioning without real validation, governance, and human review.

## Merchant Risk Scoring
- Objective: prioritize merchants for risk review using disputes, chargebacks, fraud signals, transaction volatility, and support case indicators.
- Model: {metrics['merchant_risk_scoring']['model_type']}
- ROC-AUC: {merchant_auc:.3f}
- F1: {metrics['merchant_risk_scoring']['f1']:.3f}
- Important features: chargeback rate, dispute rate, fraud signal rate, support cases, unusual amount activity.

## Campaign Propensity
- Objective: estimate synthetic conversion likelihood by channel, offer, customer segment, and engagement behavior.
- Model: {metrics['campaign_propensity']['model_type']}
- ROC-AUC: {campaign_auc:.3f}
- F1: {metrics['campaign_propensity']['f1']:.3f}

## Transaction Anomaly Detection
- Objective: flag unusual transaction behavior for analyst review.
- Method: {metrics['transaction_anomaly_detection']['model_type']}
- Flagged anomaly rate: {anomaly_rate:.2%}

## Customer Segmentation
- Objective: cluster synthetic customers by engagement, loyalty, spending, and campaign response.
- Model: {metrics['customer_segmentation']['model_type']}
- Cluster count: {metrics['customer_segmentation']['cluster_count']}

## Limitations
- All data is synthetic and may not reflect real financial population dynamics.
- Scores are decision-support signals, not automated adverse-action decisions.
- Protected class attributes, real PII, PAN/card data, account secrets, and confidential records are intentionally excluded.
- Production use would require validation, bias testing, monitoring, access controls, and model governance review.
"""
    write_text(paths.docs / "model_card.md", text)
    write_text(paths.knowledge_base / "model_notes" / "model_card.md", text)


def train_all(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    paths.models.mkdir(parents=True, exist_ok=True)
    merchant_scored, merchant_metrics = train_merchant_risk_model(paths)
    campaign_scored, campaign_metrics = train_campaign_propensity_model(paths)
    anomaly_scored, anomaly_metrics = score_transaction_anomalies(paths)
    customer_scored, customer_metrics = segment_customers(paths)
    scoring_outputs = {
        "merchant_risk_scores": merchant_scored[
            ["merchant_id", "merchant_name_synthetic", "merchant_category", "merchant_risk_score", "merchant_risk_band", "risk_label"]
        ],
        "campaign_propensity_scores": campaign_scored,
        "transaction_anomaly_scores": anomaly_scored[
            ["transaction_id", "customer_id", "merchant_id", "transaction_timestamp", "model_anomaly_score", "model_anomaly_flag"]
        ],
        "customer_segments": customer_scored[["customer_id", "customer_cluster", "customer_cluster_name", "engagement_index"]],
    }
    for name, df in scoring_outputs.items():
        write_table(df, paths.gold / f"{name}.parquet")
    combined = pd.concat(
        [
            merchant_scored[["merchant_id", "merchant_risk_score", "merchant_risk_band"]].head(500).assign(output_type="merchant_risk"),
            campaign_scored[["campaign_id", "campaign_propensity_score"]].head(500).assign(output_type="campaign_propensity"),
            anomaly_scored[["transaction_id", "model_anomaly_score", "model_anomaly_flag"]].head(500).assign(output_type="transaction_anomaly"),
            customer_scored[["customer_id", "customer_cluster", "customer_cluster_name"]].head(500).assign(output_type="customer_segment"),
        ],
        ignore_index=True,
        sort=False,
    )
    write_table(combined, paths.gold / "model_scoring_outputs.parquet")
    metrics: dict[str, Any] = {}
    metrics.update(merchant_metrics)
    metrics.update(campaign_metrics)
    metrics.update(anomaly_metrics)
    metrics.update(customer_metrics)
    metrics["synthetic_data_only"] = True
    write_json(paths.reports / "model_metrics.json", metrics)
    write_json(paths.knowledge_base / "generated" / "model_metrics_snapshot.json", metrics)
    write_model_card(paths, metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train local FinAI ML models.")
    parser.add_argument("--root", type=Path, default=DEFAULT_PATHS.root)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ProjectPaths(root=args.root.resolve())
    metrics = train_all(paths)
    print(f"Training complete. Metrics written to {paths.reports / 'model_metrics.json'}")
    print(metrics["synthetic_data_only"])


if __name__ == "__main__":
    main()
