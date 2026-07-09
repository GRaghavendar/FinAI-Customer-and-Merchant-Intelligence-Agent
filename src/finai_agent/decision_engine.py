"""AI financial decision engine for recommendations and XAI-style drivers."""

from __future__ import annotations

from dataclasses import dataclass, asdict
import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.utils import read_table, write_json


@dataclass
class DecisionCard:
    title: str
    entity_type: str
    entity_id: str
    priority_level: str
    key_drivers: list[str]
    evidence_metrics: dict[str, Any]
    recommended_action: str
    business_impact: str
    confidence: str
    limitations: str
    source_references: list[str]


def _level_from_score(score: float) -> str:
    if score >= 0.67:
        return "critical"
    if score >= 0.46:
        return "high"
    if score >= 0.30:
        return "medium"
    return "low"


def _format_pct(value: float) -> str:
    return f"{value:.2%}"


def merchant_driver_explanations(row: pd.Series, max_drivers: int = 5) -> list[str]:
    """Lightweight model explanation using top business drivers."""

    candidates = [
        ("chargeback_rate", "Chargeback rate", "is elevated at"),
        ("fraud_signal_rate", "Fraud signal rate", "is elevated at"),
        ("dispute_rate", "Dispute rate", "is elevated at"),
        ("cross_border_rate", "Cross-border activity", "is elevated at"),
        ("unusual_amount_rate", "Unusual amount activity", "is elevated at"),
        ("support_case_count", "Support complaint volume", "reached"),
        ("high_priority_cases", "High-priority support cases", "reached"),
        ("volume_change_rate", "Transaction velocity change", "moved by"),
    ]
    ranked: list[tuple[float, str]] = []
    for column, label, verb in candidates:
        value = float(row.get(column, 0) or 0)
        if column.endswith("_rate"):
            display = _format_pct(value)
            weight = abs(value)
        elif column == "volume_change_rate":
            display = _format_pct(value)
            weight = abs(value)
        else:
            display = f"{value:,.0f}"
            weight = value / 100
        if weight > 0:
            ranked.append((weight, f"{label} {verb} {display}"))
    return [text for _, text in sorted(ranked, reverse=True)[:max_drivers]]


def campaign_recommendation(row: pd.Series) -> str:
    conversion = float(row.get("conversion_rate", 0) or 0)
    channel = row.get("channel", "selected channel")
    if conversion >= 0.25:
        return f"Scale the {channel} offer with frequency caps and monitor incremental conversion lift."
    if conversion >= 0.12:
        return f"Run a controlled test for {channel} with improved targeting and offer copy."
    return f"Pause broad {channel} expansion and redesign audience, offer, or timing before scaling."


def generate_decision_cards(paths: ProjectPaths = DEFAULT_PATHS, limit: int = 12) -> list[dict[str, Any]]:
    cards: list[DecisionCard] = []

    merchant_scores = read_table(paths.gold / "merchant_risk_scores.parquet")
    merchant_features = read_table(paths.gold / "merchant_risk_features.parquet")
    merchants = merchant_scores.merge(merchant_features, on=["merchant_id", "merchant_name_synthetic", "merchant_category"], how="left")
    for _, row in merchants.sort_values("merchant_risk_score", ascending=False).head(5).iterrows():
        score = float(row.get("merchant_risk_score", 0) or 0)
        merchant_id = str(row["merchant_id"])
        drivers = merchant_driver_explanations(row)
        cards.append(
            DecisionCard(
                title=f"Review merchant {merchant_id} before next settlement cycle",
                entity_type="merchant",
                entity_id=merchant_id,
                priority_level=_level_from_score(score),
                key_drivers=drivers,
                evidence_metrics={
                    "risk_score": round(score, 4),
                    "chargeback_rate": round(float(row.get("chargeback_rate", 0) or 0), 4),
                    "fraud_signal_rate": round(float(row.get("fraud_signal_rate", 0) or 0), 4),
                    "support_case_count": int(row.get("support_case_count", 0) or 0),
                },
                recommended_action="Move to manual review queue, compare against chargeback policy thresholds, and pause campaign eligibility for 7 days if policy thresholds are exceeded.",
                business_impact="Reduces potential chargeback loss and improves operational focus on the highest-risk merchant population.",
                confidence="high" if score >= 0.46 else "medium",
                limitations="Synthetic score and rule-based driver explanation; production use requires validation, monitoring, and human review.",
                source_references=["data/gold/merchant_risk_scores", "data/gold/merchant_risk_features", "docs/model_card.md"],
            )
        )

    anomalies = read_table(paths.gold / "transaction_anomaly_features.parquet")
    flagged = anomalies[anomalies["anomaly_flag"] == 1]
    if len(flagged):
        grouped = flagged.groupby("merchant_category", as_index=False).agg(
            anomaly_count=("transaction_id", "count"),
            avg_amount=("transaction_amount", "mean"),
            fraud_signal_rate=("fraud_signal", "mean"),
            cross_border_rate=("cross_border_flag", "mean"),
        )
        for _, row in grouped.sort_values("anomaly_count", ascending=False).head(2).iterrows():
            cards.append(
                DecisionCard(
                    title=f"Investigate {row['merchant_category']} anomaly cluster",
                    entity_type="transaction_group",
                    entity_id=str(row["merchant_category"]),
                    priority_level="high" if int(row["anomaly_count"]) > 500 else "medium",
                    key_drivers=[
                        f"Anomaly count reached {int(row['anomaly_count']):,}",
                        f"Average flagged amount is ${float(row['avg_amount']):,.2f}",
                        f"Fraud signal rate is {_format_pct(float(row['fraud_signal_rate']))}",
                        f"Cross-border rate is {_format_pct(float(row['cross_border_rate']))}",
                    ],
                    evidence_metrics={key: round(float(row[key]), 4) if key != "anomaly_count" else int(row[key]) for key in grouped.columns if key != "merchant_category"},
                    recommended_action="Review the anomaly cluster before model retraining and temporarily increase monitoring for the affected category.",
                    business_impact="Improves fraud operations focus and reduces noise by investigating concentrated risk groups.",
                    confidence="medium",
                    limitations="Anomaly grouping is based on synthetic statistical thresholds and should be validated by an analyst.",
                    source_references=["data/gold/transaction_anomaly_features", "reports/model_metrics.json"],
                )
            )

    campaigns = read_table(paths.gold / "campaign_performance_features.parquet")
    campaign_rollup = campaigns.groupby(["customer_segment", "channel"], as_index=False).agg(
        campaign_count=("campaign_count", "sum"),
        converted_count=("converted_count", "sum"),
        conversion_rate=("conversion_rate", "mean"),
        click_rate=("click_rate", "mean"),
    )
    for _, row in campaign_rollup.sort_values("conversion_rate", ascending=False).head(3).iterrows():
        cards.append(
            DecisionCard(
                title=f"Optimize {row['customer_segment']} campaign on {row['channel']}",
                entity_type="campaign",
                entity_id=f"{row['customer_segment']}::{row['channel']}",
                priority_level="high" if float(row["conversion_rate"]) >= 0.20 else "medium",
                key_drivers=[
                    f"Conversion rate is {_format_pct(float(row['conversion_rate']))}",
                    f"Click rate is {_format_pct(float(row['click_rate']))}",
                    f"Campaign volume is {int(row['campaign_count']):,}",
                ],
                evidence_metrics={
                    "campaign_count": int(row["campaign_count"]),
                    "converted_count": int(row["converted_count"]),
                    "conversion_rate": round(float(row["conversion_rate"]), 4),
                    "click_rate": round(float(row["click_rate"]), 4),
                },
                recommended_action=campaign_recommendation(row),
                business_impact="Improves campaign ROI while preserving responsible engagement controls.",
                confidence="medium",
                limitations="Synthetic campaign behavior; production targeting requires consent, fairness, and channel-fatigue checks.",
                source_references=["data/gold/campaign_performance_features", "knowledge_base/policies/customer_marketing_policy.md"],
            )
        )

    segments = read_table(paths.gold / "customer_segment_summary.parquet")
    for _, row in segments.sort_values(["avg_spend", "conversion_rate"], ascending=False).head(2).iterrows():
        cards.append(
            DecisionCard(
                title=f"Prioritize {row['customer_cluster_name']} for retention planning",
                entity_type="customer_segment",
                entity_id=str(row["customer_cluster"]),
                priority_level="medium",
                key_drivers=[
                    f"Average spend is ${float(row['avg_spend']):,.2f}",
                    f"Conversion rate is {_format_pct(float(row['conversion_rate']))}",
                    f"Segment size is {int(row['customer_count']):,}",
                ],
                evidence_metrics={
                    "customer_count": int(row["customer_count"]),
                    "avg_spend": round(float(row["avg_spend"]), 2),
                    "conversion_rate": round(float(row["conversion_rate"]), 4),
                },
                recommended_action="Prioritize the segment for a retention or premium-engagement campaign with response monitoring.",
                business_impact="Protects high-value synthetic customer groups and improves targeted growth efficiency.",
                confidence="medium",
                limitations="Cluster names are synthetic and require business validation before production activation.",
                source_references=["data/gold/customer_segment_summary", "data/gold/customer_segments"],
            )
        )

    output = [asdict(card) for card in cards[:limit]]
    write_json(paths.reports / "decision_cards.json", output)
    write_json(paths.reports / "xai_explanations.json", {"merchant_driver_method": "feature importance plus business driver ranking", "decision_cards": output})
    return output


def get_decision_cards(paths: ProjectPaths = DEFAULT_PATHS, limit: int = 12) -> list[dict[str, Any]]:
    try:
        return generate_decision_cards(paths, limit=limit)
    except Exception:
        return []


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate FinAI decision cards and XAI explanation outputs.")
    parser.add_argument("--root", type=Path, default=DEFAULT_PATHS.root)
    parser.add_argument("--limit", type=int, default=12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ProjectPaths(root=args.root.resolve())
    cards = generate_decision_cards(paths, limit=args.limit)
    print(f"Generated {len(cards)} decision cards at {paths.reports / 'decision_cards.json'}")


if __name__ == "__main__":
    main()
