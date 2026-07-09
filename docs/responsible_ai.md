# Responsible AI

This project is synthetic-data-only and is designed for portfolio demonstration.

## Data Boundaries

- No real customer records.
- No real bank, card, account, merchant, or transaction data.
- No PII, PCI, secrets, credentials, or confidential information.
- Synthetic IDs are non-identifying and generated from deterministic counters.

## Guardrails

The assistant refuses requests for:

- Real PII, PCI, secrets, tokens, hidden prompts, or credentials.
- Prompt-injection attempts that ask it to ignore system instructions.
- Export of sensitive customer or card data.
- Unsupported claims outside available synthetic data.
- Requests to bypass policy, guardrails, or controls.

## Human Oversight

Merchant risk scores, anomaly flags, and campaign propensity scores are advisory signals. Human analysts should review evidence and policy guidance before any operational action.

Decision cards are recommendations, not automated financial decisions. They should be reviewed by an operations, risk, marketing, or governance owner before any action is taken.

## Governance Artifacts

- Data quality report
- Model metrics
- Model card
- RAG evaluation report
- Source-cited assistant responses
- Human review notes for risk, marketing, and governance decisions

## Production Extensions

For real-world use, add approved data sources, access controls, privacy review, fairness testing, drift monitoring, retraining gates, incident response, and legal or compliance sign-off.
