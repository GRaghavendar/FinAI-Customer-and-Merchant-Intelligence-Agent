# FinAI Customer and Merchant Intelligence Agent

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Streamlit](https://img.shields.io/badge/dashboard-Streamlit-red)
![FastAPI](https://img.shields.io/badge/api-FastAPI-green)
![LangGraph](https://img.shields.io/badge/agent-LangGraph-purple)
![Ollama](https://img.shields.io/badge/LLM-Ollama_optional-green)
![GCP](https://img.shields.io/badge/cloud-GCP_ready-blue)
![Data](https://img.shields.io/badge/data-100%25_synthetic-lightgrey)
![PII](https://img.shields.io/badge/PII%2FPCI-none-brightgreen)
![License](https://img.shields.io/badge/license-portfolio_review_only-lightgrey)

**Author:** Raghavendar Gorintla

An end-to-end synthetic financial intelligence platform that generates customer, merchant, transaction, campaign, support, and policy data; builds analytics-ready feature marts; trains decision-support models; creates explainable AI decision cards; and answers finance questions through a governed local assistant.

This project uses 100% synthetic data. It does not contain real customer data, bank data, card data, merchant data, PII, PCI, credentials, secrets, or confidential business records.

## Dashboard Preview

### AI Decision Cards Dashboard

![AI decision cards dashboard](docs/screenshots/decision-cards-overview.png)

### Decision Card Detail View

![Decision card detail view](docs/screenshots/decision-cards-detail.png)
![Transaction anomaly decision card](docs/screenshots/anomaly-decision-card.png)

### Local LLM Assistant View

![Assistant answer with local Ollama mode](docs/screenshots/assistant-ollama-answer.png)

### Deterministic Assistant Fallback

![Assistant answer with deterministic mode](docs/screenshots/assistant-deterministic-answer.png)

### Supporting Evidence View

![Assistant evidence view](docs/screenshots/assistant-ollama-evidence.png)


### FastAPI Swagger Overview

![FastAPI Swagger overview](docs/screenshots/api-swagger-overview.png)

### FastAPI Schema View

![FastAPI schema view](docs/screenshots/api-swagger-schemas.png)

### Merchant Risk API Request

![Merchant risk API request](docs/screenshots/api-merchant-risk-execute.png)

### Merchant Risk API Response

![Merchant risk API response](docs/screenshots/api-merchant-risk-response.png)

## Business Problem

Financial operations, fraud, risk, and growth teams need more than static dashboards. They need a workflow that connects merchant risk signals, customer engagement, campaign outcomes, transaction anomalies, model explanations, and policy guidance before recommending an action.

Real financial data cannot be used safely in a public portfolio project. This repository recreates that decision environment using synthetic data and local-first tooling, so the analytics, ML, RAG, and dashboard design can be reviewed without exposing private customer or bank information.

## Solution Overview

The project includes:

- Synthetic finance data generation for customers, accounts, merchants, transactions, campaigns, and support cases.
- Bronze, silver, and gold data layers for analytics and model features.
- Data quality checks for schema, duplicates, nulls, ID integrity, amount ranges, dates, and business rules.
- Merchant risk scoring with explainable driver outputs.
- Campaign propensity scoring and campaign performance analytics.
- Transaction anomaly detection for category, amount, fraud-signal, and cross-border review.
- Customer segmentation for growth, engagement, and campaign strategy.
- AI decision cards with priority, drivers, evidence metrics, recommendations, business impact, confidence, and limitations.
- Local RAG-style retrieval over policies, model notes, generated summaries, and governance documents.
- Optional Ollama wording layer for final assistant responses, with deterministic fallback when an LLM is unavailable.
- Streamlit dashboard and FastAPI service for portfolio demos.

## Architecture Diagram

```text
Synthetic Finance Data
        |
        v
Bronze / Silver Pipeline
        |
        v
Gold Feature Marts
        |
        v
ML Layer
  - RandomForestClassifier for merchant risk
  - GradientBoostingClassifier for campaign propensity
  - KMeans for customer segmentation
  - Statistical thresholding for transaction anomalies
        |
        v
Model Metrics + XAI Drivers + Decision Cards
        |
        v
RAG Evidence Layer
  - SentenceTransformer embeddings
  - Local hashing embedding fallback
        |
        v
AI Financial Analyst
  - deterministic grounded answers
  - optional Ollama wording
        |
        v
Streamlit Dashboard + FastAPI
        |
        v
GCP-Ready Mapping
  - Cloud Storage, BigQuery, Vertex AI, Vertex AI Vector Search, Cloud Run
```

```mermaid
flowchart TD
    A["Synthetic customers, merchants, accounts, transactions, campaigns, support cases"] --> B["Bronze and silver pipeline"]
    B --> C["Gold feature marts"]
    C --> D["Merchant risk: RandomForestClassifier or weighted fallback"]
    C --> E["Campaign propensity: GradientBoostingClassifier or historical-rate fallback"]
    C --> F["Transaction anomalies: 96th percentile statistical threshold"]
    C --> G["Customer segmentation: KMeans or NumPy K-means fallback"]
    D --> H["Model metrics and XAI drivers"]
    E --> H
    F --> H
    G --> H
    H --> I["Decision engine: rule-based driver ranking and recommendation cards"]
    J["Policies, model notes, data dictionary, summaries"] --> K["RAG index: SentenceTransformer embeddings or hashing fallback"]
    K --> L["Evidence retrieval"]
    I --> M["AI financial analyst: deterministic answer with optional Ollama wording"]
    L --> M
    M --> N["Streamlit dashboard"]
    M --> O["FastAPI endpoints"]
    C -.-> P["GCP: BigQuery gold tables"]
    K -.-> Q["GCP: Vertex AI Vector Search"]
    D -.-> R["GCP: Vertex AI training / registry"]
    O -.-> S["GCP: Cloud Run service"]
    A -.-> T["GCP: Cloud Storage data lake"]
```

## Tech Stack

| Layer | Tools |
|---|---|
| Language | Python |
| Data processing | pandas, numpy, pyarrow, DuckDB |
| Dashboard | Streamlit, Plotly |
| API | FastAPI, Uvicorn, Pydantic |
| Modeling | scikit-learn, joblib, deterministic scoring utilities |
| RAG evidence | SentenceTransformers with local hashing fallback |
| Agent routing | LangGraph-compatible workflow with deterministic fallback |
| Local LLM | Ollama, optional `llama3.1` |
| Storage | Local CSV/Parquet, JSON reports, local vector index |
| SQL | DuckDB SQL and BigQuery-style SQL |
| GCP mapping | Cloud Storage, BigQuery, Vertex AI, Vertex AI Vector Search, Cloud Run, Secret Manager, IAM, Cloud Build, Cloud Logging, Cloud Monitoring |
| Packaging | pyproject.toml, requirements.txt, Dockerfile |

## Data Flow

1. Generate synthetic customers, accounts, merchants, transactions, campaigns, support cases, and policy documents.
2. Write raw synthetic inputs under `data/raw/`.
3. Build bronze copies and cleaned silver tables.
4. Build gold feature marts for merchant risk, campaign performance, customer engagement, transaction anomalies, and executive KPIs.
5. Run data quality checks across schema, nulls, duplicates, IDs, amounts, dates, distributions, and finance business rules.
6. Train or simulate local ML workflows for merchant risk, campaign propensity, transaction anomalies, and customer segments.
7. Write model metrics, model cards, scoring outputs, and explainability summaries.
8. Generate AI decision cards and executive summaries.
9. Build a local vector index over policies, model notes, docs, and generated summaries.
10. Route assistant questions through guardrails, analytics tools, evidence retrieval, and optional local LLM wording.

## Features

- Executive overview for synthetic portfolio risk, campaign conversion, anomaly volume, customer segments, and recommended next actions.
- Merchant risk review with ranked high-risk merchants and explainable business drivers.
- AI decision cards for merchant review, anomaly investigation, campaign optimization, and customer strategy.
- Campaign performance analytics by customer segment and channel.
- Customer segmentation for engagement, loyalty, spend, and conversion analysis.
- Transaction anomaly review by category, amount, fraud signal, and cross-border behavior.
- Assistant tab with sample questions, optional Ollama toggle, confidence, synthetic-data status, recommendation, evidence, sources, and tool trace.
- FastAPI endpoints for health checks, assistant questions, analytics tables, decision cards, executive summaries, and merchant scoring.
- Guardrails that refuse real PII, PCI, secrets, hidden prompts, prompt injection, and unsafe extraction requests.
- Lightweight project runner so most commands go through `python run_finai.py ...`.

## Folder Structure

```text
.
|-- .github/
|   `-- workflows/
|       `-- ci.yml
|-- .streamlit/
|   `-- config.toml
|-- agent_workflows/
|   |-- campaign_growth_loop.md
|   |-- executive_risk_briefing.md
|   `-- merchant_risk_triage.md
|-- app/
|   |-- api.py
|   `-- streamlit_app.py
|-- docs/
|   |-- screenshots/
|   |-- architecture.md
|   |-- data_dictionary.md
|   |-- decision_engine.md
|   |-- model_card.md
|   `-- responsible_ai.md
|-- knowledge_base/
|   |-- campaign_briefs/
|   |-- generated/
|   |-- merchant_rules/
|   |-- model_notes/
|   `-- policies/
|-- sql/
|   |-- bigquery/
|   `-- duckdb/
|-- src/
|   `-- finai_agent/
|       |-- agent_graph.py
|       |-- config.py
|       |-- data_generator.py
|       |-- data_quality.py
|       |-- decision_engine.py
|       |-- evaluation.py
|       |-- executive_summary.py
|       |-- features.py
|       |-- guardrails.py
|       |-- modeling.py
|       |-- pipeline.py
|       |-- rag_ingestion.py
|       |-- rag_retrieval.py
|       |-- scoring.py
|       |-- tools.py
|       `-- utils.py
|-- tests/
|-- Dockerfile
|-- LICENSE
|-- pyproject.toml
|-- requirements.txt
|-- run_finai.py
`-- README.md
```

Generated folders such as `data/`, `models/`, `reports/`, and `vector_store/` are created by the project runner and are intentionally ignored by git.

## How to Run

Open PowerShell or Terminal in the project folder:

```powershell
cd finai-customer-merchant-intelligence-agent-github-ready
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python run_finai.py setup
```

Generate demo data, reports, models, decision cards, and the local vector index:

```powershell
python run_finai.py demo
```

Run the dashboard:

```powershell
python run_finai.py app
```

Streamlit will print a local URL, usually:

```text
http://localhost:8501
```

For a larger full synthetic run:

```powershell
python run_finai.py refresh
```

## AI Financial Analyst Demo Questions

Try these in the Streamlit Assistant tab:

- Which merchants need immediate review and why?
- Summarize this week's financial risk for leadership and recommend the top three actions.
- Which customer segment has the strongest campaign conversion rate?
- What policy rules apply to chargeback monitoring?
- Explain why merchant M000975 was flagged.
- Which transaction categories have the highest anomaly pressure?
- What are the main limitations of the merchant risk model?
- What actions should the operations team take next?

## Command Line Examples

Run the test suite:

```powershell
python run_finai.py test
```

Start the FastAPI service:

```powershell
python run_finai.py api
```

Ask the local agent a question from the command line:

```powershell
python -m finai_agent.agent_graph "Which merchants have the highest risk score this month?"
```

Rebuild only the local RAG evidence index:

```powershell
python -m finai_agent.rag_ingestion
```

Regenerate decision cards:

```powershell
python -m finai_agent.decision_engine
```

Run the RAG evaluation:

```powershell
python -m finai_agent.evaluation
```

## API Examples

Start the API:

```powershell
python run_finai.py api
```

Open:

```text
http://localhost:8080/docs
```

Core endpoints:

| Endpoint | Purpose |
|---|---|
| `GET /health` | Service health check |
| `POST /ask` | Ask the financial analyst |
| `POST /assistant/query` | Assistant-compatible query route |
| `GET /analytics/merchant-risk` | Top merchant risk table |
| `GET /analytics/campaign-performance` | Campaign performance summary |
| `GET /analytics/customer-segments` | Customer segment metrics |
| `GET /analytics/transaction-anomalies` | Transaction anomaly metrics |
| `GET /decisions` | AI decision cards |
| `GET /executive-summary` | Leadership summary |
| `POST /score/merchant` | Score a merchant record |

## Sample Outputs

| Output | Purpose |
|---|---|
| `data/gold/merchant_risk_features.csv` | Merchant-level risk features |
| `data/gold/merchant_risk_scores.csv` | Merchant risk scores and bands |
| `data/gold/campaign_performance_features.csv` | Segment and channel campaign performance |
| `data/gold/customer_segment_summary.csv` | Customer cluster summary |
| `data/gold/transaction_anomaly_scores.csv` | Transaction anomaly scores |
| `data/gold/executive_dashboard_metrics.csv` | Dashboard KPI rollup |
| `reports/model_metrics.json` | Model metrics and thresholds |
| `reports/decision_cards.json` | Structured AI decision cards |
| `reports/executive_summary.json` | Leadership-ready summary payload |
| `reports/rag_eval_results.json` | RAG evidence evaluation output |
| `vector_store/finai_vector_index.json` | Local retrieval index |

## RAG And Agent Workflow

The assistant classifies each user question before choosing evidence and tools:

```mermaid
flowchart LR
    A["User question"] --> B["guardrail check"]
    B -->|unsafe| C["refuse safely"]
    B -->|safe| D["classify question"]
    D -->|merchant risk| E["merchant risk tools"]
    D -->|campaign| F["campaign tools"]
    D -->|customer segments| G["customer tools"]
    D -->|transaction anomalies| H["anomaly tools"]
    D -->|policy or model docs| I["retrieve evidence"]
    D -->|leadership summary| J["executive summary"]
    E --> K["compose grounded answer"]
    F --> K
    G --> K
    H --> K
    I --> K
    J --> K
    K --> L["optional Ollama wording"]
    L --> M["answer, confidence, recommendation, sources"]
```

Routing behavior:

- Merchant review questions use merchant risk scores, feature drivers, decision cards, and policy context.
- Campaign questions use campaign performance features and responsible marketing policy notes.
- Customer questions use customer segment summaries and engagement metrics.
- Transaction anomaly questions use anomaly scores and category-level summaries.
- Policy and model questions use the local vector index over docs and knowledge-base files.
- Leadership questions combine executive summary logic, decision cards, and grounded evidence.
- If Ollama is not running, the assistant still returns deterministic grounded answers.

## Financial ML And Decisioning

The modeling layer covers four portfolio workflows plus a local evidence-retrieval layer:

| Workflow | Algorithm Used | Fallback / Notes | Purpose |
|---|---|---|---|
| Merchant risk scoring | `RandomForestClassifier` | Weighted risk scoring fallback | Prioritize merchants for manual review using chargeback, dispute, fraud, support, and transaction behavior |
| Campaign propensity | `GradientBoostingClassifier` | Historical-rate and weighted propensity fallback | Estimate responsible conversion opportunity by customer segment, channel, offer, and engagement behavior |
| Transaction anomaly scoring | 96th percentile statistical thresholding | The code documents an `IsolationForest` upgrade path, but the current implementation is threshold-based | Flag unusual transaction behavior for operations review |
| Customer segmentation | `KMeans` | NumPy K-means fallback | Group customers by spend, engagement, loyalty, and campaign behavior |
| RAG evidence retrieval | `SentenceTransformer` embeddings with `all-MiniLM-L6-v2` | Deterministic hashing embeddings fallback | Retrieve policy, model-card, data-dictionary, and summary evidence for grounded assistant answers |
| Decision card generation | Rule-based XAI-style driver ranking | Uses model scores, feature values, and business thresholds | Convert model outputs into recommended actions, confidence, limitations, and source references |

The decision engine converts these outputs into practical recommendation cards. Each card includes the entity, priority level, key drivers, evidence metrics, recommended action, business impact, confidence, limitations, and source references.

Ollama is optional and is not used for model scoring. It only rewrites the final assistant wording after the application has already selected grounded data, evidence, sources, and recommendations.

## Data Privacy Note

This project is designed for local analytics development with synthetic data only.

- No real customer records.
- No real card, bank, account, transaction, or merchant data.
- No PII or PCI.
- No secrets, tokens, credentials, or private endpoints.
- No API key is required for the default deterministic assistant path.
- Local Ollama is optional for final answer wording.

## Local Demo Options

### Streamlit Dashboard

```powershell
python run_finai.py app
```

### FastAPI

```powershell
python run_finai.py api
```

### Docker

```powershell
docker build -t finai-customer-merchant-intelligence .
docker run -p 8080:8080 finai-customer-merchant-intelligence
```

The Dockerfile starts the FastAPI service by default. Open `http://localhost:8080/docs` after the container starts.

For local Ollama wording inside Docker, pass an Ollama base URL that is reachable from the container.

Never commit API keys, private endpoints, real customer data, PII, PCI, or confidential data.

## GCP Architecture Mapping

This repository runs locally by default, but the components are organized so they map cleanly to a GCP implementation:

| Local Component | GCP Service Mapping | Purpose |
|---|---|---|
| `data/raw/`, `data/bronze/` | Cloud Storage | Synthetic raw and landing-zone data lake |
| `data/silver/`, `data/gold/` | BigQuery | Curated analytical tables and feature marts |
| DuckDB and BigQuery SQL scripts | BigQuery SQL | Warehouse views for risk, customer, campaign, and dashboard queries |
| `src/finai_agent/modeling.py` | Vertex AI Training and Model Registry | Train, register, and govern merchant risk, propensity, anomaly, and segmentation models |
| `vector_store/finai_vector_index.json` | Vertex AI Vector Search | Production-grade policy and evidence retrieval |
| `app/api.py` | Cloud Run | Serve the FastAPI analyst and scoring endpoints |
| `app/streamlit_app.py` | Cloud Run or internal Streamlit hosting | Serve the dashboard for analysts and reviewers |
| Environment variables | Secret Manager and IAM | Manage credentials, private endpoints, and least-privilege service access |
| Test and validation workflow | Cloud Build or GitHub Actions | Run compile checks, tests, and release validation |
| Logs and metrics | Cloud Logging and Cloud Monitoring | Track API health, latency, model outputs, and operational events |

The public portfolio version does not include live cloud credentials, private endpoints, real financial data, or deployment automation. The GCP section is an architecture mapping only.

## Future Improvements

- Add authentication for a hosted dashboard.
- Add managed LLM provider support behind environment variables.
- Add model drift and data drift monitoring examples.
- Add fairness and adverse-impact checks for campaign targeting simulations.
- Add downloadable executive PDF reports from the dashboard.
- Add automated screenshot generation for release documentation.
- Add linting and dependency checks to CI.

## License And Use

Copyright (c) 2026 Raghavendar Gorintla. All rights reserved.

This repository is public for portfolio review and technical evaluation only. It is not open-source software. Do not copy, republish, reuse, or present this project, screenshots, documentation, architecture, dashboard, API, data-generation logic, or code as your own work without written permission.

See `LICENSE` for the full portfolio-review terms.
