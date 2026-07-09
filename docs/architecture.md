# Architecture

This project is a local-first, GCP-ready AI Financial Decision Intelligence Platform. It uses only synthetic data and is designed to demonstrate data engineering, ML, KPI generation, explainable AI, decision cards, recommendations, RAG-supported evidence, governance, API serving, and dashboard delivery.

## Logical Flow

```mermaid
flowchart LR
  A[Synthetic finance data generator] --> B[Bronze CSV and Parquet]
  B --> C[Silver typed and validated datasets]
  C --> D[Gold analytical features]
  D --> E[ML training and scoring]
  D --> F[KPIs and analytics summaries]
  E --> G[XAI driver extraction]
  F --> H[Decision cards and executive summary]
  G --> H
  I[Policy docs, model card, controls] --> J[RAG evidence layer]
  J --> H
  H --> K[AI financial analyst]
  K --> L[FastAPI]
  K --> M[Streamlit decision dashboard]
```

## Local Components

- `data/raw`: generated synthetic CSV data.
- `data/bronze`: raw-preserved analytical files.
- `data/silver`: cleaned and typed data with referential integrity.
- `data/gold`: analytics features, scoring outputs, dashboard metrics.
- `models`: versionable local model artifacts.
- `vector_store`: local RAG index over policies, docs, metrics, and summaries.
- `reports`: model, RAG, and data quality outputs.
- `app/api.py`: FastAPI service.
- `app/streamlit_app.py`: dark financial decision intelligence dashboard and assistant UI.
- `src/finai_agent/decision_engine.py`: decision cards, XAI-style drivers, recommendations.
- `src/finai_agent/executive_summary.py`: weekly, risk, campaign, model, and next-action summaries.

## Decision And Agent Flow

1. Guardrail check rejects real PII, PCI, secrets, prompt-injection, or hidden-prompt requests.
2. Question classifier routes to decision support, executive summary, KPI, model/risk, policy, mixed, or unsafe paths.
3. Tool layer retrieves decision cards, gold analytics, model metrics, XAI drivers, anomaly summaries, campaign metrics, and RAG policy evidence.
4. Optional Ollama can rewrite the grounded context into natural language when enabled.
5. Response is formatted with a direct answer, metrics, explanations, recommendation, confidence, limitations, and sources.

## Production Design Principles

- Keep raw data immutable.
- Use typed, validated silver data for feature engineering.
- Keep gold tables stable for BI, ML, API, and RAG tools.
- Maintain model cards and evaluation reports with every training run.
- Use least-privilege access and synthetic-data boundaries by default.
