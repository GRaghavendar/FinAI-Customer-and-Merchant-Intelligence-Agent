"""FastAPI service for the FinAI assistant and analytics endpoints."""

from __future__ import annotations

from pathlib import Path
from typing import Any

try:
    from fastapi import FastAPI
    from pydantic import BaseModel, Field
except Exception:  # pragma: no cover - used only when optional API deps are absent
    FastAPI = None
    BaseModel = object

    def Field(default: Any = None, **_: Any) -> Any:
        return default

from finai_agent.agent_graph import ask
from finai_agent.config import DEFAULT_PATHS, ProjectPaths
from finai_agent.scoring import score_single_merchant
from finai_agent.tools import (
    get_anomaly_count_by_category,
    get_campaign_performance_summary,
    get_customer_segment_summary,
    get_decision_cards,
    get_executive_summary,
    get_model_metrics,
    get_top_risky_merchants,
    get_transaction_anomaly_summary,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    use_ollama: bool = Field(False, description="Attempt local Ollama/Llama answer generation after grounded analytics retrieval.")


class MerchantScoreRequest(BaseModel):
    merchant_id: str = Field(..., description="Synthetic merchant ID such as M000123")


def _paths() -> ProjectPaths:
    return ProjectPaths(root=DEFAULT_PATHS.root)


def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "finai-customer-merchant-intelligence-agent",
        "synthetic_data_only": True,
    }


def ask_question(request: AskRequest | dict[str, Any]) -> dict[str, Any]:
    question = request["question"] if isinstance(request, dict) else request.question
    use_ollama = bool(request.get("use_ollama", False)) if isinstance(request, dict) else bool(getattr(request, "use_ollama", False))
    return ask(question, _paths(), use_ollama=use_ollama)


def merchant_risk_metrics() -> list[dict[str, Any]]:
    return get_top_risky_merchants(25, _paths())


def customer_segment_metrics() -> list[dict[str, Any]]:
    return get_customer_segment_summary(_paths())


def campaign_performance_metrics() -> list[dict[str, Any]]:
    return get_campaign_performance_summary(_paths())


def model_metrics() -> dict[str, Any]:
    return get_model_metrics(_paths())


def transaction_anomaly_metrics() -> dict[str, Any]:
    return {
        "summary": get_transaction_anomaly_summary(_paths()),
        "by_category": get_anomaly_count_by_category(_paths()),
    }


def decision_cards() -> list[dict[str, Any]]:
    return get_decision_cards(12, _paths())


def executive_summary() -> dict[str, Any]:
    return get_executive_summary(_paths())


def score_merchant(request: MerchantScoreRequest | dict[str, Any]) -> dict[str, Any]:
    merchant_id = request["merchant_id"] if isinstance(request, dict) else request.merchant_id
    return score_single_merchant(merchant_id, _paths())


if FastAPI is not None:
    app = FastAPI(
        title="FinAI Customer & Merchant Intelligence Agent",
        version="0.1.0",
        description="Synthetic-data-only FinAI analytics, ML, and RAG assistant API.",
    )

    app.get("/health")(health)
    app.post("/ask")(ask_question)
    app.post("/assistant/query")(ask_question)
    app.get("/metrics/merchant-risk")(merchant_risk_metrics)
    app.get("/metrics/model")(model_metrics)
    app.get("/metrics/customer-segments")(customer_segment_metrics)
    app.get("/metrics/campaign-performance")(campaign_performance_metrics)
    app.get("/model/metrics")(model_metrics)
    app.get("/analytics/merchant-risk")(merchant_risk_metrics)
    app.get("/analytics/campaign-performance")(campaign_performance_metrics)
    app.get("/analytics/customer-segments")(customer_segment_metrics)
    app.get("/analytics/transaction-anomalies")(transaction_anomaly_metrics)
    app.get("/decisions")(decision_cards)
    app.get("/executive-summary")(executive_summary)
    app.post("/score/merchant")(score_merchant)
else:
    class LocalApp:
        title = "FinAI Customer & Merchant Intelligence Agent"

        def get(self, _: str):
            return lambda fn: fn

        def post(self, _: str):
            return lambda fn: fn

    app = LocalApp()
