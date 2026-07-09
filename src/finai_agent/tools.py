"""Approved analytics tools for the agent and API."""

from __future__ import annotations

from typing import Any

import pandas as pd

from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.rag_retrieval import retrieve
from finai_agent.scoring import score_single_merchant
from finai_agent.utils import read_json, read_table


def retrieve_policy_context(query: str, paths: ProjectPaths = DEFAULT_PATHS, top_k: int = 5) -> list[dict[str, Any]]:
    return retrieve(query, paths=paths, top_k=top_k)


def get_top_risky_merchants(n: int = 10, paths: ProjectPaths = DEFAULT_PATHS) -> list[dict[str, Any]]:
    try:
        scores = read_table(paths.gold / "merchant_risk_scores.parquet")
    except Exception:
        scores = read_table(paths.gold / "merchant_risk_features.parquet")
    if "merchant_risk_score" not in scores:
        scores["merchant_risk_score"] = scores[["chargeback_rate", "fraud_signal_rate", "dispute_rate"]].mean(axis=1)
    return (
        scores.sort_values("merchant_risk_score", ascending=False)
        .head(n)
        .round(4)
        .to_dict(orient="records")
    )


def get_customer_segment_summary(paths: ProjectPaths = DEFAULT_PATHS) -> list[dict[str, Any]]:
    try:
        df = read_table(paths.gold / "customer_segment_summary.parquet")
    except Exception:
        customers = read_table(paths.gold / "customer_engagement_features.parquet")
        df = customers.groupby("customer_segment", as_index=False).agg(
            customer_count=("customer_id", "count"),
            avg_engagement=("digital_engagement_score", "mean"),
            avg_loyalty=("loyalty_score", "mean"),
            conversion_rate=("conversion_rate", "mean"),
        )
    return df.round(4).to_dict(orient="records")


def get_campaign_performance_summary(paths: ProjectPaths = DEFAULT_PATHS) -> list[dict[str, Any]]:
    df = read_table(paths.gold / "campaign_performance_features.parquet")
    summary = df.groupby(["channel"], as_index=False).agg(
        campaign_count=("campaign_count", "sum"),
        converted_count=("converted_count", "sum"),
        open_rate=("open_rate", "mean"),
        click_rate=("click_rate", "mean"),
        conversion_rate=("conversion_rate", "mean"),
    )
    return summary.sort_values("conversion_rate", ascending=False).round(4).to_dict(orient="records")


def get_transaction_anomaly_summary(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    df = read_table(paths.gold / "transaction_anomaly_scores.parquet")
    source = read_table(paths.gold / "transaction_anomaly_features.parquet")
    flagged = source[source["anomaly_flag"] == 1]
    return {
        "anomaly_count": int(df.get("model_anomaly_flag", source["anomaly_flag"]).sum()),
        "anomaly_rate": float(df.get("model_anomaly_flag", source["anomaly_flag"]).mean()),
        "top_categories": flagged["merchant_category"].value_counts().head(5).to_dict(),
        "average_flagged_amount": float(flagged["transaction_amount"].mean()) if len(flagged) else 0.0,
        "fraud_signal_rate_flagged": float(flagged["fraud_signal"].mean()) if len(flagged) else 0.0,
    }


def get_model_metrics(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    return read_json(paths.reports / "model_metrics.json", default={})


def get_decision_cards(limit: int = 12, paths: ProjectPaths = DEFAULT_PATHS) -> list[dict[str, Any]]:
    from finai_agent.decision_engine import generate_decision_cards

    return generate_decision_cards(paths, limit=limit)


def get_executive_summary(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    from finai_agent.executive_summary import generate_executive_summary

    return generate_executive_summary(paths)


def get_xai_explanations(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    try:
        return read_json(paths.reports / "xai_explanations.json", default={})
    except Exception:
        get_decision_cards(paths=paths)
        return read_json(paths.reports / "xai_explanations.json", default={})


def get_merchants_above_threshold(threshold: float = 0.46, paths: ProjectPaths = DEFAULT_PATHS) -> list[dict[str, Any]]:
    merchants = read_table(paths.gold / "merchant_risk_scores.parquet")
    return merchants[merchants["merchant_risk_score"] >= threshold].sort_values("merchant_risk_score", ascending=False).round(4).to_dict(orient="records")


def get_campaign_conversion_by_segment(paths: ProjectPaths = DEFAULT_PATHS) -> list[dict[str, Any]]:
    campaigns = read_table(paths.gold / "campaign_performance_features.parquet")
    summary = campaigns.groupby(["customer_segment", "channel"], as_index=False).agg(
        campaign_count=("campaign_count", "sum"),
        converted_count=("converted_count", "sum"),
        conversion_rate=("conversion_rate", "mean"),
        click_rate=("click_rate", "mean"),
    )
    return summary.sort_values("conversion_rate", ascending=False).round(4).to_dict(orient="records")


def get_anomaly_count_by_category(paths: ProjectPaths = DEFAULT_PATHS) -> list[dict[str, Any]]:
    anomalies = read_table(paths.gold / "transaction_anomaly_features.parquet")
    flagged = anomalies[anomalies["anomaly_flag"] == 1]
    summary = flagged.groupby("merchant_category", as_index=False).agg(
        anomaly_count=("transaction_id", "count"),
        avg_amount=("transaction_amount", "mean"),
        fraud_signal_rate=("fraud_signal", "mean"),
    )
    return summary.sort_values("anomaly_count", ascending=False).round(4).to_dict(orient="records")


def get_customer_segment_revenue_summary(paths: ProjectPaths = DEFAULT_PATHS) -> list[dict[str, Any]]:
    customers = read_table(paths.gold / "customer_engagement_features.parquet")
    summary = customers.groupby("customer_segment", as_index=False).agg(
        customer_count=("customer_id", "count"),
        total_spend=("total_spend", "sum"),
        avg_spend=("total_spend", "mean"),
        conversion_rate=("conversion_rate", "mean"),
        engagement_index=("engagement_index", "mean"),
    )
    return summary.sort_values("total_spend", ascending=False).round(4).to_dict(orient="records")


def run_safe_sql_query(predefined_query_name: str, paths: ProjectPaths = DEFAULT_PATHS) -> Any:
    queries = {
        "merchant_risk": lambda: get_top_risky_merchants(10, paths),
        "merchants_above_threshold": lambda: get_merchants_above_threshold(0.46, paths),
        "customer_segments": lambda: get_customer_segment_summary(paths),
        "customer_segment_revenue": lambda: get_customer_segment_revenue_summary(paths),
        "campaign_performance": lambda: get_campaign_performance_summary(paths),
        "campaign_conversion_by_segment": lambda: get_campaign_conversion_by_segment(paths),
        "transaction_anomalies": lambda: get_transaction_anomaly_summary(paths),
        "anomaly_count_by_category": lambda: get_anomaly_count_by_category(paths),
    }
    if predefined_query_name not in queries:
        raise ValueError(f"Unsupported predefined query: {predefined_query_name}")
    return queries[predefined_query_name]()


def explain_merchant(merchant_id: str, paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    scored = score_single_merchant(merchant_id, paths)
    if not scored.get("found"):
        return scored
    drivers = {
        "chargeback_rate": scored.get("chargeback_rate", 0),
        "dispute_rate": scored.get("dispute_rate", 0),
        "fraud_signal_rate": scored.get("fraud_signal_rate", 0),
        "support_case_count": scored.get("support_case_count", 0),
        "high_priority_cases": scored.get("high_priority_cases", 0),
        "volume_change_rate": scored.get("volume_change_rate", 0),
    }
    return {
        "merchant_id": merchant_id,
        "risk_score": scored.get("merchant_risk_score"),
        "risk_band": scored.get("merchant_risk_band"),
        "drivers": drivers,
        "found": True,
    }


def generate_business_recommendation(context: dict[str, Any] | list[dict[str, Any]]) -> str:
    if isinstance(context, list) and context:
        return "Prioritize the highest-scoring synthetic merchants for analyst review, cite policy thresholds, and compare chargeback/fraud drivers before outreach."
    if isinstance(context, dict) and context.get("anomaly_count", 0):
        return "Investigate high-amount, cross-border, and fraud-signal anomalies first, then review merchant categories with concentrated flags."
    return "Use the retrieved evidence and gold metrics as decision support, then require human review before operational action."
