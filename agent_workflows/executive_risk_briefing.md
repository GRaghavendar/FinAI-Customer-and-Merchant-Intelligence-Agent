# Executive Risk Briefing Workflow

## Trigger

A leader asks for a current-state summary of synthetic merchant risk, customer engagement, campaigns, or transaction anomalies.

## Inputs

- `data/gold/executive_dashboard_metrics`
- `reports/business_summary.md`
- `reports/model_metrics.json`
- `reports/data_quality_report.json`
- `reports/rag_eval_results.json`

## Agent Steps

1. Classify the request as `mixed`.
2. Retrieve dashboard metrics and business summary.
3. Pull anomaly and merchant risk summaries.
4. Add policy or model limitations if the answer includes risk scoring.
5. Return a short executive answer with evidence and next action.

## Output Template

- Headline
- Metric evidence
- Main driver
- Business implication
- Recommended next action
- Limitation
