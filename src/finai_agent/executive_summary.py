"""Executive summary generator for financial decision intelligence."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.decision_engine import generate_decision_cards
from finai_agent.tools import get_campaign_performance_summary, get_model_metrics, get_transaction_anomaly_summary
from finai_agent.utils import read_table, write_json, write_text


def generate_executive_summary(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    executive = read_table(paths.gold / "executive_dashboard_metrics.parquet").iloc[0].to_dict()
    model_metrics = get_model_metrics(paths)
    anomaly_summary = get_transaction_anomaly_summary(paths)
    campaign_summary = get_campaign_performance_summary(paths)
    decision_cards = generate_decision_cards(paths, limit=8)
    top_campaign = campaign_summary[0] if campaign_summary else {}
    risk_metrics = model_metrics.get("merchant_risk_scoring", {})
    actions_by_type: dict[str, str] = {}
    for card in decision_cards:
        entity_type = card.get("entity_type", "general")
        if entity_type not in actions_by_type:
            actions_by_type[entity_type] = card["recommended_action"]
    recommended_actions = []
    for entity_type in ["merchant", "transaction_group", "campaign", "customer_segment"]:
        if entity_type in actions_by_type:
            recommended_actions.append(actions_by_type[entity_type])
    recommended_actions = recommended_actions[:5]

    summary = {
        "weekly_summary": (
            f"Processed {int(executive.get('total_transactions', 0)):,} synthetic transactions with "
            f"{int(executive.get('high_risk_merchant_count', 0)):,} merchants flagged for risk review and "
            f"{int(executive.get('transaction_anomaly_count', 0)):,} transaction anomalies."
        ),
        "risk_summary": (
            f"Portfolio chargeback rate is {float(executive.get('portfolio_chargeback_rate', 0)):.2%}; "
            f"merchant risk model ROC-AUC is {float(risk_metrics.get('roc_auc', 0)):.3f} on synthetic validation data."
        ),
        "campaign_summary": (
            f"Best channel by average conversion is {top_campaign.get('channel', 'n/a')} at "
            f"{float(top_campaign.get('conversion_rate', 0)):.2%}."
        ),
        "model_performance_summary": (
            f"Merchant model type: {risk_metrics.get('model_type', 'n/a')}; "
            f"F1: {float(risk_metrics.get('f1', 0)):.3f}. Anomaly rate: {float(anomaly_summary.get('anomaly_rate', 0)):.2%}."
        ),
        "recommended_next_actions": recommended_actions,
        "synthetic_data_only": True,
    }

    markdown = f"""# Executive Summary

Synthetic data only. This summary is generated from local gold tables, model outputs, and decision cards.

## Weekly Summary
{summary['weekly_summary']}

## Risk Summary
{summary['risk_summary']}

## Campaign Summary
{summary['campaign_summary']}

## Model Performance Summary
{summary['model_performance_summary']}

## Recommended Next Actions
{chr(10).join(f"- {action}" for action in summary['recommended_next_actions'])}

## Limitations
All insights are generated from synthetic data and require human review before operational use.
"""
    write_text(paths.reports / "executive_summary.md", markdown)
    write_json(paths.reports / "executive_summary.json", summary)
    return summary


def get_executive_summary(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, Any]:
    return generate_executive_summary(paths)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate the FinAI executive summary report.")
    parser.add_argument("--root", type=Path, default=DEFAULT_PATHS.root)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ProjectPaths(root=args.root.resolve())
    generate_executive_summary(paths)
    print(f"Executive summary written to {paths.reports / 'executive_summary.md'}")


if __name__ == "__main__":
    main()
