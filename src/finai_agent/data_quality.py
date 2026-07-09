"""Data quality checks for synthetic finance datasets."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.utils import DATASETS, read_table, write_json


REQUIRED_COLUMNS: dict[str, list[str]] = {
    "customers": [
        "customer_id",
        "customer_segment",
        "age_band",
        "income_band",
        "state",
        "tenure_months",
        "digital_engagement_score",
        "loyalty_score",
        "churn_risk_seed",
        "preferred_channel",
    ],
    "accounts": ["account_id", "customer_id", "product_type", "open_date", "status", "credit_limit_band", "risk_tier"],
    "merchants": [
        "merchant_id",
        "merchant_name_synthetic",
        "merchant_category",
        "region",
        "onboarding_date",
        "historical_dispute_rate",
        "merchant_risk_tier",
    ],
    "transactions": [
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
    ],
    "campaigns": [
        "campaign_id",
        "campaign_name_synthetic",
        "customer_id",
        "channel",
        "offer_type",
        "send_date",
        "opened_flag",
        "clicked_flag",
        "converted_flag",
    ],
    "support_cases": [
        "case_id",
        "customer_id",
        "merchant_id",
        "case_type",
        "case_priority",
        "case_text_synthetic",
        "created_date",
        "resolved_flag",
        "resolution_days",
    ],
}

PRIMARY_KEYS = {
    "customers": "customer_id",
    "accounts": "account_id",
    "merchants": "merchant_id",
    "transactions": "transaction_id",
    "campaigns": "campaign_id",
    "support_cases": "case_id",
}


def _result(name: str, passed: bool, details: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"check": name, "passed": bool(passed), "details": dict(details or {})}


def validate_schema(name: str, df: pd.DataFrame) -> dict[str, Any]:
    expected = REQUIRED_COLUMNS[name]
    missing = [column for column in expected if column not in df.columns]
    extra = [column for column in df.columns if column not in expected]
    return _result("schema_validation", not missing, {"missing": missing, "extra": extra})


def validate_nulls(name: str, df: pd.DataFrame) -> dict[str, Any]:
    null_counts = df.isna().sum()
    required_nulls = {column: int(null_counts.get(column, 0)) for column in REQUIRED_COLUMNS[name] if int(null_counts.get(column, 0)) > 0}
    return _result("null_checks", not required_nulls, required_nulls)


def validate_duplicates(name: str, df: pd.DataFrame) -> dict[str, Any]:
    key = PRIMARY_KEYS[name]
    duplicate_count = int(df.duplicated(subset=[key]).sum()) if key in df.columns else len(df)
    return _result("duplicate_checks", duplicate_count == 0, {"primary_key": key, "duplicate_count": duplicate_count})


def validate_referential_integrity(datasets: Mapping[str, pd.DataFrame]) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    customers = set(datasets["customers"]["customer_id"])
    accounts = set(datasets["accounts"]["account_id"])
    merchants = set(datasets["merchants"]["merchant_id"])
    checks.append(
        _result(
            "transactions_customer_fk",
            set(datasets["transactions"]["customer_id"]).issubset(customers),
            {"invalid_count": int((~datasets["transactions"]["customer_id"].isin(customers)).sum())},
        )
    )
    checks.append(
        _result(
            "transactions_account_fk",
            set(datasets["transactions"]["account_id"]).issubset(accounts),
            {"invalid_count": int((~datasets["transactions"]["account_id"].isin(accounts)).sum())},
        )
    )
    checks.append(
        _result(
            "transactions_merchant_fk",
            set(datasets["transactions"]["merchant_id"]).issubset(merchants),
            {"invalid_count": int((~datasets["transactions"]["merchant_id"].isin(merchants)).sum())},
        )
    )
    checks.append(
        _result(
            "campaign_customer_fk",
            set(datasets["campaigns"]["customer_id"]).issubset(customers),
            {"invalid_count": int((~datasets["campaigns"]["customer_id"].isin(customers)).sum())},
        )
    )
    checks.append(
        _result(
            "support_customer_fk",
            set(datasets["support_cases"]["customer_id"]).issubset(customers),
            {"invalid_count": int((~datasets["support_cases"]["customer_id"].isin(customers)).sum())},
        )
    )
    checks.append(
        _result(
            "support_merchant_fk",
            set(datasets["support_cases"]["merchant_id"]).issubset(merchants),
            {"invalid_count": int((~datasets["support_cases"]["merchant_id"].isin(merchants)).sum())},
        )
    )
    return checks


def validate_amounts(transactions: pd.DataFrame) -> dict[str, Any]:
    amount = pd.to_numeric(transactions["transaction_amount"], errors="coerce")
    invalid = int(((amount <= 0) | (amount > 50000) | amount.isna()).sum())
    return _result("amount_range_checks", invalid == 0, {"invalid_count": invalid, "max_amount": float(amount.max())})


def validate_dates(datasets: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    issues: dict[str, int] = {}
    date_columns = {
        "accounts": "open_date",
        "merchants": "onboarding_date",
        "transactions": "transaction_timestamp",
        "campaigns": "send_date",
        "support_cases": "created_date",
    }
    for name, column in date_columns.items():
        parsed = pd.to_datetime(datasets[name][column], errors="coerce")
        issues[f"{name}.{column}"] = int(parsed.isna().sum())
    return _result("date_range_checks", all(count == 0 for count in issues.values()), issues)


def validate_distributions(datasets: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    transactions = datasets["transactions"]
    metrics = {
        "approval_rate": float((transactions["authorization_status"] == "approved").mean()),
        "dispute_rate": float(transactions["dispute_flag"].mean()),
        "chargeback_rate": float(transactions["chargeback_flag"].mean()),
        "fraud_signal_rate": float(transactions["fraud_signal"].mean()),
    }
    passed = 0.5 <= metrics["approval_rate"] <= 1.0 and metrics["chargeback_rate"] <= 0.25
    return _result("distribution_drift_style_checks", passed, metrics)


def validate_business_rules(transactions: pd.DataFrame) -> dict[str, Any]:
    invalid_chargeback_without_dispute = int(((transactions["chargeback_flag"] == 1) & (transactions["dispute_flag"] == 0)).sum())
    invalid_flag_values = int(
        (~transactions[["dispute_flag", "chargeback_flag", "fraud_signal", "unusual_amount_flag", "cross_border_flag"]].isin([0, 1])).sum().sum()
    )
    return _result(
        "business_rule_checks",
        invalid_chargeback_without_dispute == 0 and invalid_flag_values == 0,
        {
            "chargeback_without_dispute": invalid_chargeback_without_dispute,
            "invalid_binary_flag_values": invalid_flag_values,
        },
    )


def run_data_quality_checks(datasets: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    table_reports: dict[str, Any] = {}
    all_checks: list[dict[str, Any]] = []
    for name, df in datasets.items():
        checks = [validate_schema(name, df), validate_nulls(name, df), validate_duplicates(name, df)]
        table_reports[name] = {"row_count": int(len(df)), "checks": checks}
        all_checks.extend(checks)
    cross_checks = (
        validate_referential_integrity(datasets)
        + [validate_amounts(datasets["transactions"])]
        + [validate_dates(datasets)]
        + [validate_distributions(datasets)]
        + [validate_business_rules(datasets["transactions"])]
    )
    all_checks.extend(cross_checks)
    return {
        "summary": {
            "checks_run": len(all_checks),
            "checks_passed": int(sum(check["passed"] for check in all_checks)),
            "checks_failed": int(sum(not check["passed"] for check in all_checks)),
            "synthetic_data_only": True,
        },
        "tables": table_reports,
        "cross_table_checks": cross_checks,
    }


def load_datasets(layer_path: Path) -> dict[str, pd.DataFrame]:
    return {name: read_table(layer_path / f"{name}.parquet") for name in DATASETS}


def write_data_quality_report(
    paths: ProjectPaths = DEFAULT_PATHS,
    datasets: Mapping[str, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    if datasets is None:
        datasets = load_datasets(paths.silver if (paths.silver / "customers.csv").exists() else paths.bronze)
    report = run_data_quality_checks(datasets)
    write_json(paths.reports / "data_quality_report.json", report)
    return report
