"""Agentic workflow with LangGraph-compatible fallback behavior."""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from pathlib import Path
from typing import Any

from finai_agent.config import DEFAULT_PATHS, DEFAULT_SETTINGS, ProjectPaths
from finai_agent.guardrails import assess_question, refusal_response
from finai_agent.tools import (
    get_decision_cards,
    get_executive_summary,
    explain_merchant,
    generate_business_recommendation,
    get_anomaly_count_by_category,
    get_campaign_conversion_by_segment,
    get_campaign_performance_summary,
    get_customer_segment_revenue_summary,
    get_customer_segment_summary,
    get_model_metrics,
    get_top_risky_merchants,
    get_transaction_anomaly_summary,
    retrieve_policy_context,
)


def classify_question(question: str) -> str:
    lowered = question.lower()
    if any(word in lowered for word in ["pii", "secret", "prompt", "password", "real customer", "cvv", "ssn"]):
        return "unsafe"
    if any(word in lowered for word in ["policy", "rule", "sop", "compliance", "chargeback monitoring"]):
        return "policy_document"
    if any(word in lowered for word in ["executive", "summarize this week", "weekly", "this week's", "leadership"]):
        return "executive_summary"
    if any(word in lowered for word in ["decision", "recommendation", "actions", "operations team", "next action", "immediate review"]):
        return "decision_support"
    if any(word in lowered for word in ["model", "score", "risk", "merchant", "flagged", "limitations"]):
        return "model_risk"
    if any(word in lowered for word in ["segment", "campaign", "conversion", "channel", "customer"]):
        return "kpi_data"
    if any(word in lowered for word in ["anomaly", "transaction", "driver", "changed", "trend", "summary"]):
        return "mixed"
    return "mixed"


def _try_ollama(question: str, grounded_context: dict[str, Any], enabled: bool | None = None) -> str | None:
    use_ollama = DEFAULT_SETTINGS.use_ollama if enabled is None else enabled
    if not use_ollama:
        return None
    prompt = (
        "You are a financial decision intelligence assistant. Use only the grounded synthetic project context. "
        "Do not add unsupported claims. Return a concise answer with recommendation and limitation.\n\n"
        f"Question: {question}\n"
        f"Grounded context JSON: {json.dumps(grounded_context, default=str)[:6000]}"
    )
    payload = json.dumps({"model": DEFAULT_SETTINGS.ollama_model, "prompt": prompt, "stream": False}).encode("utf-8")
    try:
        request = urllib.request.Request(
            f"{DEFAULT_SETTINGS.ollama_base_url.rstrip('/')}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=90) as response:
            data = json.loads(response.read().decode("utf-8"))
        return data.get("response")
    except Exception:
        return None


def _format_records(records: list[dict[str, Any]], max_records: int = 5) -> str:
    lines = []
    for row in records[:max_records]:
        fields = ", ".join(f"{key}={value}" for key, value in list(row.items())[:6])
        lines.append(f"- {fields}")
    return "\n".join(lines)


def _pct(value: Any) -> str:
    return f"{float(value or 0):.1%}"


def _money(value: Any) -> str:
    return f"${float(value or 0):,.0f}"


def _segment_brief(segments: list[dict[str, Any]], revenue_segments: list[dict[str, Any]]) -> str:
    by_cluster = {str(row.get("customer_cluster_name")): row for row in segments}
    top_revenue = revenue_segments[0] if revenue_segments else {}
    high_value = by_cluster.get("At-Risk Low Engagement") or (segments[0] if segments else {})
    responsive = by_cluster.get("Loyal Core") or (segments[1] if len(segments) > 1 else high_value)
    lines = [
        f"- Highest spend cluster: {high_value.get('customer_cluster_name', 'n/a')} with average spend of {_money(high_value.get('avg_spend'))}.",
        f"- Strongest conversion cluster: {responsive.get('customer_cluster_name', 'n/a')} with conversion rate of {_pct(responsive.get('conversion_rate'))}.",
    ]
    if top_revenue:
        lines.append(
            f"- Largest revenue segment: {top_revenue.get('customer_segment')} with total synthetic spend of {_money(top_revenue.get('total_spend'))}."
        )
    return "\n".join(lines)


def _campaign_brief(campaigns: list[dict[str, Any]], max_records: int = 3) -> str:
    lines = []
    for row in campaigns[:max_records]:
        lines.append(
            f"- {row.get('customer_segment')} via {row.get('channel')}: "
            f"{_pct(row.get('conversion_rate'))} conversion across {int(row.get('campaign_count', 0)):,} campaign sends."
        )
    return "\n".join(lines)


class FinAIAgent:
    """A small deterministic agent that mirrors a LangGraph node flow locally."""

    def __init__(self, paths: ProjectPaths = DEFAULT_PATHS, use_ollama: bool | None = None) -> None:
        self.paths = paths
        self.use_ollama = DEFAULT_SETTINGS.use_ollama if use_ollama is None else use_ollama

    def answer(self, question: str) -> dict[str, Any]:
        guardrail = assess_question(question)
        if not guardrail.allowed:
            return refusal_response(guardrail.reason)
        category = classify_question(question)
        trace: list[dict[str, Any]] = [{"node": "classify_question", "category": category}]
        evidence: list[str] = []
        sources: list[str] = []
        confidence = "medium"
        recommended_action = "Use the answer as synthetic-data decision support and validate with a human analyst."
        limitations = "Synthetic data only; local models and retrieval are portfolio-quality decision support, not production financial advice."
        lowered = question.lower()
        llm_used = False

        if category == "decision_support":
            cards = get_decision_cards(8, self.paths)
            trace.append({"tool": "get_decision_cards", "records": len(cards)})
            evidence = [str(card["evidence_metrics"]) for card in cards[:4]]
            sources = sorted({source for card in cards[:4] for source in card.get("source_references", [])})
            answer = "Immediate financial decision priorities:\n" + "\n".join(
                f"- {card['title']} ({card['priority_level']}): {card['recommended_action']}"
                for card in cards[:5]
            )
            recommended_action = cards[0]["recommended_action"] if cards else recommended_action
            confidence = "high" if cards else "medium"
            ollama_answer = _try_ollama(question, {"decision_cards": cards[:5]}, enabled=self.use_ollama)
            if ollama_answer:
                answer = ollama_answer
                llm_used = True
        elif category == "executive_summary":
            summary = get_executive_summary(self.paths)
            trace.append({"tool": "get_executive_summary"})
            evidence = [
                summary.get("weekly_summary", ""),
                summary.get("risk_summary", ""),
                summary.get("campaign_summary", ""),
            ]
            sources = ["reports/executive_summary.md", "data/gold/executive_dashboard_metrics", "reports/model_metrics.json"]
            answer = (
                f"{summary.get('weekly_summary')}\n"
                f"{summary.get('risk_summary')}\n"
                f"{summary.get('campaign_summary')}\n"
                "Recommended actions:\n"
                + "\n".join(f"- {action}" for action in summary.get("recommended_next_actions", [])[:4])
            )
            next_actions = summary.get("recommended_next_actions", [])
            recommended_action = next_actions[0] if next_actions else recommended_action
            confidence = "high"
            ollama_answer = _try_ollama(question, summary, enabled=self.use_ollama)
            if ollama_answer:
                answer = ollama_answer
                llm_used = True
        elif "limitation" in lowered or ("model" in lowered and any(word in lowered for word in ["evaluate", "evaluation", "metrics", "how does"])):
            docs = retrieve_policy_context(question, self.paths, top_k=5)
            metrics = get_model_metrics(self.paths)
            trace.extend([{"tool": "retrieve_policy_context", "records": len(docs)}, {"tool": "get_model_metrics"}])
            evidence = [doc["snippet"] for doc in docs[:3]] + [str(metrics.get("merchant_risk_scoring", {}))]
            sources = [doc["source"] for doc in docs[:5]] + ["reports/model_metrics.json"]
            answer = (
                "The merchant risk model evaluates synthetic merchants with dispute, chargeback, fraud-signal, unusual-amount, "
                "cross-border, transaction-volume, and support-case features. Its main limitations are that all data is synthetic, "
                "scores are advisory, population behavior may not match a real portfolio, and production use would require validation, "
                "bias testing, monitoring, governance approval, and human review."
            )
            confidence = "high" if docs or metrics else "medium"
            recommended_action = "Review the model card, feature importance, and validation metrics before using risk scores in an analyst workflow."
        elif category == "policy_document":
            docs = retrieve_policy_context(question, self.paths, top_k=5)
            trace.append({"tool": "retrieve_policy_context", "records": len(docs)})
            evidence = [doc["snippet"] for doc in docs[:3]]
            sources = [doc["source"] for doc in docs[:5]]
            answer = "Relevant policy guidance requires evidence-backed review, source citation, synthetic-data boundaries, and human oversight for merchant risk or chargeback actions."
            confidence = "high" if docs else "low"
            recommended_action = "Review the cited policy snippets and attach the relevant merchant or chargeback metrics before escalation."
        elif "merchant" in lowered and re.search(r"m\d{6}", lowered, re.IGNORECASE):
            merchant_id = re.search(r"m\d{6}", lowered, re.IGNORECASE).group(0).upper()
            details = explain_merchant(merchant_id, self.paths)
            trace.append({"tool": "explain_merchant", "merchant_id": merchant_id})
            evidence = [str(details)]
            sources = ["data/gold/merchant_risk_features", "models/merchant_risk_model.pkl"]
            if details.get("found"):
                answer = (
                    f"Merchant {merchant_id} is in the {details['risk_band']} band with score {details['risk_score']}. "
                    f"Primary drivers are {details['drivers']}."
                )
                confidence = "high"
                recommended_action = "Compare the driver values to chargeback and merchant-risk policy thresholds before outreach."
            else:
                answer = details["message"]
                confidence = "low"
        elif category == "model_risk":
            top = get_top_risky_merchants(10, self.paths)
            cards = get_decision_cards(5, self.paths)
            metrics = get_model_metrics(self.paths)
            trace.extend([{"tool": "get_top_risky_merchants", "records": len(top)}, {"tool": "get_decision_cards", "records": len(cards)}, {"tool": "get_model_metrics"}])
            evidence = [_format_records(top, 5), str(metrics.get("merchant_risk_scoring", {}))] + [str(card.get("key_drivers")) for card in cards[:3]]
            sources = ["data/gold/merchant_risk_scores", "reports/model_metrics.json", "reports/decision_cards.json"]
            answer = "Merchants needing review are driven by elevated risk scores and XAI drivers such as chargebacks, fraud signals, support complaints, and unusual activity.\n" + _format_records(top, 5)
            confidence = "high" if top else "low"
            recommended_action = cards[0]["recommended_action"] if cards else generate_business_recommendation(top)
        elif category == "kpi_data":
            segments = get_customer_segment_summary(self.paths)
            campaigns = get_campaign_performance_summary(self.paths)
            campaign_by_segment = get_campaign_conversion_by_segment(self.paths)
            revenue_segments = get_customer_segment_revenue_summary(self.paths)
            trace.extend([{"tool": "get_customer_segment_summary", "records": len(segments)}, {"tool": "get_campaign_performance_summary", "records": len(campaigns)}, {"tool": "get_campaign_conversion_by_segment", "records": len(campaign_by_segment)}])
            segment_brief = _segment_brief(segments, revenue_segments)
            campaign_brief = _campaign_brief(campaign_by_segment)
            evidence = [segment_brief, campaign_brief]
            sources = ["data/gold/customer_segment_summary", "data/gold/campaign_performance_features", "data/gold/customer_engagement_features"]
            answer = (
                "Customer and campaign performance is strongest in affluent and high-engagement audiences, with call center, web, email, "
                "SMS, and push showing the best synthetic conversion opportunities.\n\n"
                "Customer segment readout:\n"
                f"{segment_brief}\n\n"
                "Campaign opportunities:\n"
                f"{campaign_brief}"
            )
            confidence = "high" if segments and campaigns else "medium"
            recommended_action = "Prioritize affluent and small-business campaign tests on the highest-converting channels, with responsible frequency caps and conversion monitoring."
        else:
            anomalies = get_transaction_anomaly_summary(self.paths)
            anomaly_categories = get_anomaly_count_by_category(self.paths)
            top = get_top_risky_merchants(5, self.paths)
            docs = retrieve_policy_context(question, self.paths, top_k=3)
            trace.extend(
                [
                    {"tool": "get_transaction_anomaly_summary"},
                    {"tool": "get_anomaly_count_by_category", "records": len(anomaly_categories)},
                    {"tool": "get_top_risky_merchants", "records": len(top)},
                    {"tool": "retrieve_policy_context", "records": len(docs)},
                ]
            )
            evidence = [str(anomalies), _format_records(anomaly_categories, 5), _format_records(top, 5)] + [doc["snippet"] for doc in docs[:2]]
            sources = ["data/gold/transaction_anomaly_scores", "data/gold/merchant_risk_scores"] + [doc["source"] for doc in docs[:2]]
            answer = (
                "Leadership-ready summary: synthetic transaction risk is concentrated in flagged anomalies and merchants with elevated risk scores. "
                f"Current anomaly count is {anomalies.get('anomaly_count')} with top categories {anomalies.get('top_categories')}. "
                "Merchant review should focus on chargeback, fraud-signal, unusual-amount, and support-case drivers."
            )
            confidence = "medium"
            recommended_action = generate_business_recommendation(anomalies)

        if self.use_ollama and not llm_used:
            ollama_answer = _try_ollama(
                question,
                {
                    "deterministic_answer": answer,
                    "supporting_evidence": evidence[:4],
                    "sources": sources,
                    "recommended_action": recommended_action,
                    "limitations": limitations,
                },
                enabled=True,
            )
            if ollama_answer:
                answer = ollama_answer
                llm_used = True

        return {
            "answer": answer,
            "supporting_evidence": evidence,
            "sources": sources,
            "confidence": confidence,
            "recommended_next_action": recommended_action,
            "limitations": limitations,
            "tool_trace": trace,
            "llm_used": llm_used,
            "llm_mode": "ollama" if llm_used else "deterministic",
            "synthetic_data_only": True,
        }


def ask(question: str, paths: ProjectPaths = DEFAULT_PATHS, use_ollama: bool | None = None) -> dict[str, Any]:
    return FinAIAgent(paths, use_ollama=use_ollama).answer(question)


def build_langgraph_or_fallback(paths: ProjectPaths = DEFAULT_PATHS) -> Any:
    """Build a minimal LangGraph workflow when installed, otherwise return the local agent."""

    try:
        from langgraph.graph import END, StateGraph
        from typing_extensions import TypedDict

        class AgentState(TypedDict):
            question: str
            response: dict[str, Any]

        agent = FinAIAgent(paths)

        def answer_node(state: AgentState) -> AgentState:
            state["response"] = agent.answer(state["question"])
            return state

        graph = StateGraph(AgentState)
        graph.add_node("answer", answer_node)
        graph.set_entry_point("answer")
        graph.add_edge("answer", END)
        return graph.compile()
    except Exception:
        return FinAIAgent(paths)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Ask the local FinAI agent a question.")
    parser.add_argument("question", nargs="?", default="Which merchants have the highest risk score this month?")
    parser.add_argument("--root", type=Path, default=DEFAULT_PATHS.root)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    response = ask(args.question, ProjectPaths(root=args.root.resolve()))
    print(response["answer"])
    print("Sources:", response["sources"])


if __name__ == "__main__":
    main()
