"""Bronze, silver, and gold data pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_object_dtype, is_string_dtype

from finai_agent.config import DEFAULT_PATHS, DEFAULT_SETTINGS, ProjectPaths, Settings
from finai_agent.data_generator import write_generated_data
from finai_agent.data_quality import write_data_quality_report
from finai_agent.utils import DATASETS, ensure_dirs, normalize_series, read_table, safe_divide, write_json, write_table, write_text


def load_bronze(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, pd.DataFrame]:
    return {name: read_table(paths.bronze / f"{name}.parquet") for name in DATASETS}


def clean_silver_dataset(name: str, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.drop_duplicates()
    for column in df.columns:
        if is_object_dtype(df[column]) or is_string_dtype(df[column]):
            df[column] = df[column].astype(str).str.strip()
    if name == "customers":
        df["digital_engagement_score"] = pd.to_numeric(df["digital_engagement_score"], errors="coerce").clip(0, 100)
        df["loyalty_score"] = pd.to_numeric(df["loyalty_score"], errors="coerce").clip(0, 100)
        df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce").clip(lower=0).astype("Int64")
    if name == "accounts":
        df["open_date"] = pd.to_datetime(df["open_date"], errors="coerce")
    if name == "merchants":
        df["onboarding_date"] = pd.to_datetime(df["onboarding_date"], errors="coerce")
        df["historical_dispute_rate"] = pd.to_numeric(df["historical_dispute_rate"], errors="coerce").clip(0, 1)
    if name == "transactions":
        df["transaction_timestamp"] = pd.to_datetime(df["transaction_timestamp"], errors="coerce")
        df["transaction_amount"] = pd.to_numeric(df["transaction_amount"], errors="coerce")
        df = df[df["transaction_amount"].between(0.01, 50000)]
        for column in ["dispute_flag", "chargeback_flag", "fraud_signal", "unusual_amount_flag", "cross_border_flag"]:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).clip(0, 1).astype(int)
        df.loc[df["chargeback_flag"].eq(1), "dispute_flag"] = 1
    if name == "campaigns":
        df["send_date"] = pd.to_datetime(df["send_date"], errors="coerce")
        for column in ["opened_flag", "clicked_flag", "converted_flag"]:
            df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0).clip(0, 1).astype(int)
    if name == "support_cases":
        df["created_date"] = pd.to_datetime(df["created_date"], errors="coerce")
        df["resolved_flag"] = pd.to_numeric(df["resolved_flag"], errors="coerce").fillna(0).clip(0, 1).astype(int)
        df["resolution_days"] = pd.to_numeric(df["resolution_days"], errors="coerce").clip(lower=0)
    return df.dropna(subset=[column for column in df.columns if column.endswith("_id")]).reset_index(drop=True)


def build_silver(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, pd.DataFrame]:
    ensure_dirs([paths.silver])
    bronze = load_bronze(paths)
    silver: dict[str, pd.DataFrame] = {}
    valid_customers: set[str] | None = None
    valid_accounts: set[str] | None = None
    valid_merchants: set[str] | None = None
    for name in DATASETS:
        silver[name] = clean_silver_dataset(name, bronze[name])
        if name == "customers":
            valid_customers = set(silver[name]["customer_id"])
        if name == "accounts":
            assert valid_customers is not None
            silver[name] = silver[name][silver[name]["customer_id"].isin(valid_customers)]
            valid_accounts = set(silver[name]["account_id"])
        if name == "merchants":
            valid_merchants = set(silver[name]["merchant_id"])
        if name == "transactions":
            assert valid_customers is not None and valid_accounts is not None and valid_merchants is not None
            silver[name] = silver[name][
                silver[name]["customer_id"].isin(valid_customers)
                & silver[name]["account_id"].isin(valid_accounts)
                & silver[name]["merchant_id"].isin(valid_merchants)
            ]
        if name == "campaigns":
            assert valid_customers is not None
            silver[name] = silver[name][silver[name]["customer_id"].isin(valid_customers)]
        if name == "support_cases":
            assert valid_customers is not None and valid_merchants is not None
            silver[name] = silver[name][
                silver[name]["customer_id"].isin(valid_customers) & silver[name]["merchant_id"].isin(valid_merchants)
            ]
        write_table(silver[name], paths.silver / f"{name}.parquet")
    write_data_quality_report(paths, silver)
    return silver


def build_merchant_daily_kpis(transactions: pd.DataFrame) -> pd.DataFrame:
    tx = transactions.copy()
    tx["transaction_date"] = pd.to_datetime(tx["transaction_timestamp"]).dt.date
    grouped = tx.groupby(["merchant_id", "transaction_date", "merchant_category"], as_index=False).agg(
        transaction_count=("transaction_id", "count"),
        total_amount=("transaction_amount", "sum"),
        avg_amount=("transaction_amount", "mean"),
        dispute_count=("dispute_flag", "sum"),
        chargeback_count=("chargeback_flag", "sum"),
        fraud_signal_count=("fraud_signal", "sum"),
        approved_count=("authorization_status", lambda s: int((s == "approved").sum())),
    )
    grouped["dispute_rate"] = safe_divide(grouped["dispute_count"], grouped["transaction_count"])
    grouped["chargeback_rate"] = safe_divide(grouped["chargeback_count"], grouped["transaction_count"])
    grouped["fraud_signal_rate"] = safe_divide(grouped["fraud_signal_count"], grouped["transaction_count"])
    grouped["approval_rate"] = safe_divide(grouped["approved_count"], grouped["transaction_count"])
    return grouped.round(4)


def build_merchant_risk_features(
    transactions: pd.DataFrame,
    merchants: pd.DataFrame,
    support_cases: pd.DataFrame,
) -> pd.DataFrame:
    tx = transactions.copy()
    tx["transaction_month"] = pd.to_datetime(tx["transaction_timestamp"]).dt.to_period("M").astype(str)
    merchant_tx = tx.groupby("merchant_id", as_index=False).agg(
        transaction_count=("transaction_id", "count"),
        total_amount=("transaction_amount", "sum"),
        avg_amount=("transaction_amount", "mean"),
        max_amount=("transaction_amount", "max"),
        dispute_count=("dispute_flag", "sum"),
        chargeback_count=("chargeback_flag", "sum"),
        fraud_signal_count=("fraud_signal", "sum"),
        unusual_amount_count=("unusual_amount_flag", "sum"),
        cross_border_count=("cross_border_flag", "sum"),
        active_months=("transaction_month", "nunique"),
    )
    merchant_tx["dispute_rate"] = safe_divide(merchant_tx["dispute_count"], merchant_tx["transaction_count"])
    merchant_tx["chargeback_rate"] = safe_divide(merchant_tx["chargeback_count"], merchant_tx["transaction_count"])
    merchant_tx["fraud_signal_rate"] = safe_divide(merchant_tx["fraud_signal_count"], merchant_tx["transaction_count"])
    merchant_tx["unusual_amount_rate"] = safe_divide(merchant_tx["unusual_amount_count"], merchant_tx["transaction_count"])
    merchant_tx["cross_border_rate"] = safe_divide(merchant_tx["cross_border_count"], merchant_tx["transaction_count"])
    monthly = tx.groupby(["merchant_id", "transaction_month"], as_index=False).agg(monthly_amount=("transaction_amount", "sum"))
    monthly_change = monthly.sort_values(["merchant_id", "transaction_month"])
    monthly_change["prior_amount"] = monthly_change.groupby("merchant_id")["monthly_amount"].shift(1)
    monthly_change["volume_change_rate"] = safe_divide(
        monthly_change["monthly_amount"] - monthly_change["prior_amount"].fillna(monthly_change["monthly_amount"]),
        monthly_change["prior_amount"].fillna(monthly_change["monthly_amount"]).replace(0, np.nan).fillna(1),
    )
    max_change = monthly_change.groupby("merchant_id", as_index=False)["volume_change_rate"].max()
    cases = support_cases.groupby("merchant_id", as_index=False).agg(
        support_case_count=("case_id", "count"),
        high_priority_cases=("case_priority", lambda s: int(s.isin(["high", "critical"]).sum())),
        avg_resolution_days=("resolution_days", "mean"),
        unresolved_cases=("resolved_flag", lambda s: int((s == 0).sum())),
    )
    features = merchants.merge(merchant_tx, on="merchant_id", how="left").merge(max_change, on="merchant_id", how="left").merge(cases, on="merchant_id", how="left")
    numeric_cols = [
        "transaction_count",
        "total_amount",
        "avg_amount",
        "max_amount",
        "dispute_count",
        "chargeback_count",
        "fraud_signal_count",
        "unusual_amount_count",
        "cross_border_count",
        "active_months",
        "dispute_rate",
        "chargeback_rate",
        "fraud_signal_rate",
        "unusual_amount_rate",
        "cross_border_rate",
        "volume_change_rate",
        "support_case_count",
        "high_priority_cases",
        "avg_resolution_days",
        "unresolved_cases",
    ]
    features[numeric_cols] = features[numeric_cols].fillna(0)
    features["risk_label"] = (
        (features["merchant_risk_tier"].eq("high"))
        | (features["chargeback_rate"] > 0.03)
        | (features["fraud_signal_rate"] > 0.05)
        | (features["high_priority_cases"] >= 5)
    ).astype(int)
    return features.round(4)


def build_customer_engagement_features(
    customers: pd.DataFrame,
    accounts: pd.DataFrame,
    transactions: pd.DataFrame,
    campaigns: pd.DataFrame,
) -> pd.DataFrame:
    tx = transactions.groupby("customer_id", as_index=False).agg(
        transaction_count=("transaction_id", "count"),
        total_spend=("transaction_amount", "sum"),
        avg_transaction_amount=("transaction_amount", "mean"),
        dispute_count=("dispute_flag", "sum"),
        fraud_signal_count=("fraud_signal", "sum"),
    )
    account_features = accounts.groupby("customer_id", as_index=False).agg(
        account_count=("account_id", "count"),
        active_account_count=("status", lambda s: int((s == "active").sum())),
        high_risk_account_count=("risk_tier", lambda s: int((s == "high").sum())),
    )
    campaign = campaigns.groupby("customer_id", as_index=False).agg(
        campaign_count=("campaign_id", "count"),
        opened_count=("opened_flag", "sum"),
        clicked_count=("clicked_flag", "sum"),
        converted_count=("converted_flag", "sum"),
    )
    features = customers.merge(account_features, on="customer_id", how="left").merge(tx, on="customer_id", how="left").merge(campaign, on="customer_id", how="left")
    fill_cols = [column for column in features.columns if column not in customers.columns]
    features[fill_cols] = features[fill_cols].fillna(0)
    features["conversion_rate"] = safe_divide(features["converted_count"], features["campaign_count"])
    features["click_rate"] = safe_divide(features["clicked_count"], features["campaign_count"])
    features["open_rate"] = safe_divide(features["opened_count"], features["campaign_count"])
    features["engagement_index"] = (
        normalize_series(features["digital_engagement_score"]) * 0.35
        + normalize_series(features["loyalty_score"]) * 0.25
        + normalize_series(features["transaction_count"]) * 0.2
        + normalize_series(features["conversion_rate"]) * 0.2
    )
    return features.round(4)


def build_transaction_anomaly_features(transactions: pd.DataFrame) -> pd.DataFrame:
    tx = transactions.copy()
    stats = tx.groupby("merchant_category")["transaction_amount"].agg(["mean", "std"]).reset_index()
    tx = tx.merge(stats, on="merchant_category", how="left")
    tx["std"] = tx["std"].replace(0, np.nan).fillna(tx["transaction_amount"].std())
    tx["amount_zscore_by_category"] = (tx["transaction_amount"] - tx["mean"]) / tx["std"]
    tx["anomaly_score"] = (
        normalize_series(tx["amount_zscore_by_category"].abs()) * 0.45
        + tx["unusual_amount_flag"].astype(float) * 0.2
        + tx["fraud_signal"].astype(float) * 0.18
        + tx["cross_border_flag"].astype(float) * 0.1
        + tx["chargeback_flag"].astype(float) * 0.07
    )
    tx["anomaly_flag"] = (tx["anomaly_score"] >= tx["anomaly_score"].quantile(0.96)).astype(int)
    return tx[
        [
            "transaction_id",
            "customer_id",
            "account_id",
            "merchant_id",
            "transaction_timestamp",
            "transaction_amount",
            "channel",
            "merchant_category",
            "authorization_status",
            "dispute_flag",
            "chargeback_flag",
            "fraud_signal",
            "unusual_amount_flag",
            "cross_border_flag",
            "amount_zscore_by_category",
            "anomaly_score",
            "anomaly_flag",
        ]
    ].round(4)


def build_campaign_performance_features(campaigns: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    joined = campaigns.merge(customers[["customer_id", "customer_segment", "preferred_channel"]], on="customer_id", how="left")
    grouped = joined.groupby(["customer_segment", "channel", "offer_type"], as_index=False).agg(
        campaign_count=("campaign_id", "count"),
        opened_count=("opened_flag", "sum"),
        clicked_count=("clicked_flag", "sum"),
        converted_count=("converted_flag", "sum"),
    )
    grouped["open_rate"] = safe_divide(grouped["opened_count"], grouped["campaign_count"])
    grouped["click_rate"] = safe_divide(grouped["clicked_count"], grouped["campaign_count"])
    grouped["conversion_rate"] = safe_divide(grouped["converted_count"], grouped["campaign_count"])
    return grouped.round(4)


def build_executive_dashboard_metrics(
    transactions: pd.DataFrame,
    merchant_risk: pd.DataFrame,
    campaign_perf: pd.DataFrame,
    anomalies: pd.DataFrame,
) -> pd.DataFrame:
    metrics = {
        "total_transactions": int(len(transactions)),
        "total_transaction_amount": float(transactions["transaction_amount"].sum()),
        "approval_rate": float((transactions["authorization_status"] == "approved").mean()),
        "portfolio_dispute_rate": float(transactions["dispute_flag"].mean()),
        "portfolio_chargeback_rate": float(transactions["chargeback_flag"].mean()),
        "high_risk_merchant_count": int((merchant_risk["risk_label"] == 1).sum()),
        "average_merchant_risk_score_proxy": float(
            (
                normalize_series(merchant_risk["dispute_rate"]) * 0.35
                + normalize_series(merchant_risk["chargeback_rate"]) * 0.3
                + normalize_series(merchant_risk["fraud_signal_rate"]) * 0.2
                + normalize_series(merchant_risk["support_case_count"]) * 0.15
            ).mean()
        ),
        "campaign_conversion_rate": float(safe_divide(campaign_perf["converted_count"].sum(), campaign_perf["campaign_count"].sum())),
        "transaction_anomaly_count": int(anomalies["anomaly_flag"].sum()),
    }
    return pd.DataFrame([metrics]).round(4)


def write_business_summary(paths: ProjectPaths, gold: dict[str, pd.DataFrame]) -> None:
    executive = gold["executive_dashboard_metrics"].iloc[0].to_dict()
    top_merchants = gold["merchant_risk_features"].sort_values(
        ["risk_label", "chargeback_rate", "fraud_signal_rate"], ascending=False
    ).head(5)
    merchant_lines = "\n".join(
        f"- {row.merchant_id} | {row.merchant_name_synthetic} | {row.merchant_category} | "
        f"chargeback={row.chargeback_rate:.2%} | fraud={row.fraud_signal_rate:.2%} | cases={int(row.support_case_count)}"
        for row in top_merchants.itertuples(index=False)
    )
    text = f"""# Business Summary

Leadership-ready summary of current synthetic customer and merchant risk trends.

Synthetic data only. This summary is generated from local bronze/silver/gold pipeline outputs.

## Portfolio Snapshot
- Transactions analyzed: {int(executive['total_transactions']):,}
- Total synthetic transaction amount: ${executive['total_transaction_amount']:,.2f}
- Approval rate: {executive['approval_rate']:.2%}
- Portfolio dispute rate: {executive['portfolio_dispute_rate']:.2%}
- Portfolio chargeback rate: {executive['portfolio_chargeback_rate']:.2%}
- High-risk merchant count: {int(executive['high_risk_merchant_count']):,}
- Campaign conversion rate: {executive['campaign_conversion_rate']:.2%}
- Transaction anomaly count: {int(executive['transaction_anomaly_count']):,}

## Top Merchant Risk Candidates
{merchant_lines}

## Recommended Action
Prioritize review of merchants with elevated chargeback, fraud, unusual amount, and support case indicators. Pair operational outreach with policy-guided monitoring and human review before action.
"""
    write_text(paths.reports / "business_summary.md", text)
    write_text(paths.knowledge_base / "generated" / "business_summary.md", text)


def build_gold(paths: ProjectPaths = DEFAULT_PATHS) -> dict[str, pd.DataFrame]:
    ensure_dirs([paths.gold, paths.reports, paths.knowledge_base / "generated"])
    datasets = {name: read_table(paths.silver / f"{name}.parquet") for name in DATASETS}
    gold = {
        "merchant_daily_kpis": build_merchant_daily_kpis(datasets["transactions"]),
        "merchant_risk_features": build_merchant_risk_features(datasets["transactions"], datasets["merchants"], datasets["support_cases"]),
        "customer_engagement_features": build_customer_engagement_features(
            datasets["customers"], datasets["accounts"], datasets["transactions"], datasets["campaigns"]
        ),
        "transaction_anomaly_features": build_transaction_anomaly_features(datasets["transactions"]),
        "campaign_performance_features": build_campaign_performance_features(datasets["campaigns"], datasets["customers"]),
    }
    gold["executive_dashboard_metrics"] = build_executive_dashboard_metrics(
        datasets["transactions"],
        gold["merchant_risk_features"],
        gold["campaign_performance_features"],
        gold["transaction_anomaly_features"],
    )
    for name, df in gold.items():
        write_table(df, paths.gold / f"{name}.parquet")
    write_business_summary(paths, gold)
    return gold


def run_pipeline(
    paths: ProjectPaths = DEFAULT_PATHS,
    settings: Settings = DEFAULT_SETTINGS,
    generate: bool = True,
) -> dict[str, pd.DataFrame]:
    ensure_dirs([paths.raw, paths.bronze, paths.silver, paths.gold, paths.reports, paths.models, paths.vector_store])
    if generate:
        write_generated_data(paths, settings)
    build_silver(paths)
    gold = build_gold(paths)
    manifest = {
        "synthetic_data_only": True,
        "bronze_tables": DATASETS,
        "silver_tables": DATASETS,
        "gold_tables": sorted(gold.keys()),
        "local_storage": str(paths.data),
    }
    write_json(paths.reports / "pipeline_manifest.json", manifest)
    return gold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local FinAI pipeline.")
    parser.add_argument("--root", type=Path, default=DEFAULT_PATHS.root)
    parser.add_argument("--customers", type=int, default=DEFAULT_SETTINGS.customers)
    parser.add_argument("--merchants", type=int, default=DEFAULT_SETTINGS.merchants)
    parser.add_argument("--transactions", type=int, default=DEFAULT_SETTINGS.transactions)
    parser.add_argument("--campaigns", type=int, default=DEFAULT_SETTINGS.campaigns)
    parser.add_argument("--support-cases", type=int, default=DEFAULT_SETTINGS.support_cases)
    parser.add_argument("--seed", type=int, default=DEFAULT_SETTINGS.seed)
    parser.add_argument("--skip-generate", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ProjectPaths(root=args.root.resolve())
    settings = replace(
        DEFAULT_SETTINGS,
        customers=args.customers,
        merchants=args.merchants,
        transactions=args.transactions,
        campaigns=args.campaigns,
        support_cases=args.support_cases,
        seed=args.seed,
    )
    run_pipeline(paths=paths, settings=settings, generate=not args.skip_generate)
    print(f"Pipeline completed under {paths.root}")


if __name__ == "__main__":
    main()
