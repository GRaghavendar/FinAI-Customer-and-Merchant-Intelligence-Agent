"""Streamlit dashboard for the FinAI decision intelligence platform."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from finai_agent.agent_graph import ask
from finai_agent.config import ProjectPaths
from finai_agent.tools import (
    get_anomaly_count_by_category,
    get_campaign_conversion_by_segment,
    get_campaign_performance_summary,
    get_customer_segment_revenue_summary,
    get_customer_segment_summary,
    get_decision_cards,
    get_executive_summary,
    get_model_metrics,
    get_top_risky_merchants,
    get_transaction_anomaly_summary,
)
from finai_agent.utils import read_json, read_table


PATHS = ProjectPaths(root=ROOT)
ACCENT = "#B88A00"
TEAL = "#0F766E"
RISK = "#C2413D"
INK = "#24302F"
PAPER = "#FCFBF7"
PANEL = "#FFFFFF"


def _load_table(name: str):
    return read_table(PATHS.gold / f"{name}.parquet")


def run_dashboard() -> None:
    try:
        import pandas as pd
        import plotly.express as px
        import streamlit as st
    except Exception as exc:
        print("Install dashboard dependencies with `pip install -r requirements.txt`.")
        print(exc)
        return

    def pct(value: float | int | None) -> str:
        return f"{float(value or 0):.1%}"

    def score(value: float | int | None) -> str:
        return f"{float(value or 0):.3f}"

    def money(value: float | int | None) -> str:
        return f"${float(value or 0):,.0f}"

    def section_kpis(items: list[tuple[str, str]]) -> None:
        cols = st.columns(len(items))
        for col, (label, value) in zip(cols, items):
            col.metric(label, value)

    def feature_importance_frame(metrics: dict) -> pd.DataFrame:
        importance = metrics.get("merchant_risk_scoring", {}).get("feature_importance", {})
        return (
            pd.DataFrame([{"feature": key, "importance": value} for key, value in importance.items()])
            .sort_values("importance", ascending=False)
            .head(10)
        )

    def show_decision_card(card: dict) -> None:
        level = card.get("priority_level", "medium")
        color = {"critical": RISK, "high": "#F59E0B", "medium": TEAL, "low": "#8DA3AF"}.get(level, TEAL)
        drivers = "".join(f"<li>{driver}</li>" for driver in card.get("key_drivers", [])[:4])
        sources = ", ".join(card.get("source_references", [])[:3])
        st.markdown(
            f"""
            <div class="decision-card" style="border-left-color:{color};">
              <div class="decision-topline">
                <span class="pill" style="background:{color};">{level.upper()}</span>
                <span>{card.get('entity_type', 'entity')} | {card.get('entity_id', '')}</span>
              </div>
              <h3>{card.get('title', 'Decision card')}</h3>
              <ul>{drivers}</ul>
              <p><b>Recommended action:</b> {card.get('recommended_action', '')}</p>
              <p><b>Business impact:</b> {card.get('business_impact', '')}</p>
              <p class="source-line">Sources: {sources}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.set_page_config(page_title="FinAI Decision Intelligence", layout="wide")
    st.markdown(
        f"""
        <style>
          .stApp {{
            background: linear-gradient(180deg, #FFFFFF 0%, #FCFBF7 58%, #F7F4EA 100%);
            color: {INK};
          }}
          h1, h2, h3, h4, .stMarkdown, label, p {{
            color: {INK};
          }}
          [data-testid="stHeader"] {{
            background: rgba(255, 255, 255, 0.88);
          }}
          [data-testid="stMetric"] {{
            background: {PANEL};
            border: 1px solid rgba(184, 138, 0, 0.16);
            border-radius: 8px;
            padding: 14px 16px;
            box-shadow: 0 10px 24px rgba(36, 48, 47, 0.06);
          }}
          [data-testid="stMetricLabel"] p {{
            color: #66706F;
          }}
          [data-testid="stMetricValue"] {{
            color: #27413F;
          }}
          .platform-hero {{
            border: 1px solid rgba(184, 138, 0, 0.18);
            background: linear-gradient(135deg, rgba(255,255,255,0.98), rgba(250,247,237,0.88));
            padding: 28px 30px;
            border-radius: 8px;
            margin: 8px 0 22px 0;
            box-shadow: 0 16px 38px rgba(36, 48, 47, 0.07);
          }}
          .platform-hero h1 {{
            font-size: 44px;
            line-height: 1.05;
            margin: 0 0 10px 0;
          }}
          .platform-hero p {{
            color: #53605F;
            max-width: 980px;
            font-size: 16px;
          }}
          .decision-card {{
            background: #FFFFFF;
            border: 1px solid rgba(184, 138, 0, 0.16);
            border-left: 6px solid {ACCENT};
            border-radius: 8px;
            padding: 16px 18px;
            margin-bottom: 14px;
            box-shadow: 0 10px 24px rgba(36, 48, 47, 0.06);
          }}
          .decision-card h3 {{
            margin: 8px 0;
            font-size: 20px;
          }}
          .decision-card li, .decision-card p {{
            color: #3C4746;
          }}
          .decision-topline {{
            display: flex;
            gap: 10px;
            align-items: center;
            color: #66706F;
            font-size: 13px;
          }}
          .pill {{
            color: #FFFFFF;
            border-radius: 999px;
            padding: 3px 9px;
            font-weight: 700;
            font-size: 11px;
          }}
          .source-line {{
            color: #7A817E !important;
            font-size: 12px;
          }}
          div[data-baseweb="tab-list"] {{
            gap: 8px;
          }}
          button[data-baseweb="tab"] {{
            background: #FFFFFF;
            border: 1px solid rgba(184, 138, 0, 0.12);
            border-radius: 8px 8px 0 0;
            color: {INK};
          }}
          button[data-baseweb="tab"][aria-selected="true"] {{
            background: #FFF4CC;
            border-color: rgba(184, 138, 0, 0.30);
            color: #715400;
          }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="platform-hero">
          <h1>AI Financial Decision Intelligence Platform</h1>
          <p>ML-driven synthetic finance analytics for merchant risk, transaction anomalies, customer segments, campaign optimization, explainable drivers, and executive recommendations.</p>
          <p><b>Synthetic data only.</b> No real customer, bank, card, PCI, PII, or confidential information is used.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "Executive Overview",
            "Merchant Risk Review",
            "Campaign Performance",
            "Customer Segments",
            "Transaction Anomalies",
            "AI Decision Cards",
            "Assistant",
        ]
    )

    metrics = get_model_metrics(PATHS)
    executive = _load_table("executive_dashboard_metrics").iloc[0]
    decisions = get_decision_cards(10, PATHS)

    with tabs[0]:
        summary = get_executive_summary(PATHS)
        section_kpis(
            [
                ("Transactions", f"{int(executive['total_transactions']):,}"),
                ("Synthetic Volume", money(executive["total_transaction_amount"])),
                ("Approval Rate", pct(executive["approval_rate"])),
                ("High-Risk Merchants", f"{int(executive['high_risk_merchant_count']):,}"),
                ("Anomalies", f"{int(executive['transaction_anomaly_count']):,}"),
            ]
        )
        st.subheader("Executive Summary")
        st.write(summary.get("weekly_summary", ""))
        st.write(summary.get("risk_summary", ""))
        st.write(summary.get("campaign_summary", ""))
        st.subheader("Recommended Next Actions")
        for action in summary.get("recommended_next_actions", [])[:5]:
            st.markdown(f"- {action}")
        merchant_kpis = _load_table("merchant_daily_kpis")
        daily = merchant_kpis.groupby("transaction_date", as_index=False)["total_amount"].sum()
        fig = px.area(daily, x="transaction_date", y="total_amount", title="Synthetic Transaction Volume", color_discrete_sequence=[TEAL])
        fig.update_layout(template="plotly_white", paper_bgcolor=PAPER, plot_bgcolor="#FFFFFF", font_color=INK)
        st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        top = pd.DataFrame(get_top_risky_merchants(25, PATHS))
        risk_metrics = metrics.get("merchant_risk_scoring", {})
        section_kpis(
            [
                ("Merchant Risk ROC-AUC", score(risk_metrics.get("roc_auc"))),
                ("Precision", pct(risk_metrics.get("precision"))),
                ("Recall", pct(risk_metrics.get("recall"))),
                ("F1", score(risk_metrics.get("f1"))),
            ]
        )
        if not top.empty:
            fig = px.bar(
                top.head(15),
                x="merchant_risk_score",
                y="merchant_id",
                color="merchant_category",
                orientation="h",
                title="Top Merchant Review Queue",
                color_discrete_sequence=["#B88A00", "#0F766E", "#C2413D", "#4F7EA8", "#8E6AAE"],
            )
            fig.update_layout(template="plotly_white", paper_bgcolor=PAPER, plot_bgcolor="#FFFFFF", font_color=INK)
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(top, use_container_width=True)
        importance_df = feature_importance_frame(metrics)
        if not importance_df.empty:
            fig = px.bar(importance_df, x="importance", y="feature", orientation="h", title="Explainable Risk Drivers", color_discrete_sequence=[ACCENT])
            fig.update_layout(template="plotly_white", paper_bgcolor=PAPER, plot_bgcolor="#FFFFFF", font_color=INK)
            st.plotly_chart(fig, use_container_width=True)

    with tabs[2]:
        campaign_summary = pd.DataFrame(get_campaign_performance_summary(PATHS))
        conversion_by_segment = pd.DataFrame(get_campaign_conversion_by_segment(PATHS))
        if not campaign_summary.empty:
            best = campaign_summary.iloc[0]
            section_kpis(
                [
                    ("Best Channel", str(best["channel"])),
                    ("Best Conversion", pct(best["conversion_rate"])),
                    ("Campaigns", f"{int(campaign_summary['campaign_count'].sum()):,}"),
                    ("Conversions", f"{int(campaign_summary['converted_count'].sum()):,}"),
                ]
            )
            fig = px.bar(campaign_summary, x="channel", y="conversion_rate", title="Conversion by Channel", color="channel")
            fig.update_layout(template="plotly_white", paper_bgcolor=PAPER, plot_bgcolor="#FFFFFF", font_color=INK)
            st.plotly_chart(fig, use_container_width=True)
        st.subheader("Segment and Channel Opportunities")
        st.dataframe(conversion_by_segment.head(30), use_container_width=True)

    with tabs[3]:
        segments = pd.DataFrame(get_customer_segment_summary(PATHS))
        revenue = pd.DataFrame(get_customer_segment_revenue_summary(PATHS))
        if not revenue.empty:
            top_segment = revenue.iloc[0]
            section_kpis(
                [
                    ("Top Revenue Segment", str(top_segment["customer_segment"])),
                    ("Segment Spend", money(top_segment["total_spend"])),
                    ("Avg Spend", money(top_segment["avg_spend"])),
                    ("Conversion", pct(top_segment["conversion_rate"])),
                ]
            )
            fig = px.treemap(revenue, path=["customer_segment"], values="total_spend", color="conversion_rate", title="Customer Segment Value Map", color_continuous_scale="Tealgrn")
            fig.update_layout(template="plotly_white", paper_bgcolor=PAPER, font_color=INK)
            st.plotly_chart(fig, use_container_width=True)
        st.dataframe(segments, use_container_width=True)

    with tabs[4]:
        anomaly_summary = get_transaction_anomaly_summary(PATHS)
        by_category = pd.DataFrame(get_anomaly_count_by_category(PATHS))
        section_kpis(
            [
                ("Flagged Transactions", f"{int(anomaly_summary.get('anomaly_count', 0)):,}"),
                ("Anomaly Rate", pct(anomaly_summary.get("anomaly_rate"))),
                ("Avg Flagged Amount", f"${float(anomaly_summary.get('average_flagged_amount', 0)):,.2f}"),
                ("Fraud Signal Rate", pct(anomaly_summary.get("fraud_signal_rate_flagged"))),
            ]
        )
        if not by_category.empty:
            fig = px.bar(by_category, x="merchant_category", y="anomaly_count", color="fraud_signal_rate", title="Anomaly Clusters by Category", color_continuous_scale="OrRd")
            fig.update_layout(template="plotly_white", paper_bgcolor=PAPER, plot_bgcolor="#FFFFFF", font_color=INK)
            st.plotly_chart(fig, use_container_width=True)
        anomalies = _load_table("transaction_anomaly_features")
        st.dataframe(anomalies.sort_values("anomaly_score", ascending=False).head(75), use_container_width=True)

    with tabs[5]:
        st.subheader("Top AI Decision Cards")
        if decisions:
            left, right = st.columns(2)
            for idx, card in enumerate(decisions[:8]):
                with left if idx % 2 == 0 else right:
                    show_decision_card(card)
        else:
            st.warning("Decision cards are not available. Run the pipeline and model training first.")

    with tabs[6]:
        st.subheader("AI Financial Analyst")
        starter = st.selectbox(
            "Try a decision-intelligence question",
            [
                "Which merchants need immediate review and why?",
                "Which campaign should we prioritize?",
                "What customer segment is most valuable?",
                "Summarize this week's financial risk.",
                "What actions should the operations team take next?",
            ],
        )
        use_llm = st.toggle(
            "Use local LLM via Ollama for final answer wording",
            value=False,
            help="When enabled, the app sends only grounded synthetic metrics, decision cards, and retrieved context to local Ollama. If Ollama is unavailable, it falls back to deterministic templates.",
        )
        st.caption("LLM is optional. The platform still works fully with deterministic financial analyst templates.")
        question = st.chat_input("Ask about financial risk, campaigns, segments, anomalies, policies, or recommendations")
        if st.button("Ask selected question") and not question:
            question = starter
        if question:
            response = ask(question, PATHS, use_ollama=use_llm)
            st.markdown(f"### Answer\n{response['answer']}")
            cols = st.columns(3)
            cols[0].metric("Confidence", response.get("confidence", "medium"))
            cols[1].metric("Synthetic Data", "Yes")
            cols[2].metric("LLM Mode", response.get("llm_mode", "deterministic"))
            if use_llm and not response.get("llm_used"):
                st.warning("Local LLM was enabled, but Ollama did not respond. Showing deterministic grounded answer instead.")
            elif response.get("llm_used"):
                st.success("Local Ollama generated the final wording from grounded synthetic context.")
            st.subheader("Recommendation")
            st.success(response.get("recommended_next_action", "Use the insight as decision support."))
            with st.expander("Supporting evidence", expanded=False):
                for snippet in response.get("supporting_evidence", [])[:4]:
                    st.markdown(snippet)
            with st.expander("Sources", expanded=False):
                source_rows = [{"source": source} for source in response.get("sources", [])]
                if source_rows:
                    st.dataframe(pd.DataFrame(source_rows), use_container_width=True, hide_index=True)
                else:
                    st.caption("No source references returned.")
            trace = response.get("tool_trace", [])
            if trace:
                with st.expander("Tool trace", expanded=False):
                    st.dataframe(pd.DataFrame(trace), use_container_width=True)


if __name__ == "__main__":
    run_dashboard()
