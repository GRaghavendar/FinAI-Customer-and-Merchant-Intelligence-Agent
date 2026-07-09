# Merchant Risk Triage Workflow

## Trigger

A merchant appears in the top risk queue or exceeds chargeback, fraud-signal, dispute, support-case, or volume-change thresholds.

## Inputs

- `data/gold/merchant_risk_features`
- `data/gold/merchant_risk_scores`
- `reports/model_metrics.json`
- `knowledge_base/policies/merchant_risk_review_policy.md`
- `knowledge_base/policies/chargeback_monitoring_policy.md`

## Agent Steps

1. Classify the request as `model_risk`.
2. Retrieve top merchant risk records.
3. Explain the selected merchant using driver features.
4. Retrieve merchant and chargeback policy evidence.
5. Produce a review-ready response with confidence and limitations.

## Output Template

- Merchant ID
- Risk band and score
- Top drivers
- Relevant policy evidence
- Recommended next action
- Synthetic-data limitation
