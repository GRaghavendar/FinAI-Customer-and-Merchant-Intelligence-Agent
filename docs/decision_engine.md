# Decision Engine

The decision engine turns synthetic gold tables, ML scores, XAI-style drivers, anomaly summaries, campaign metrics, customer segment metrics, and policy references into structured business recommendation cards.

RAG is used as supporting evidence, not as the primary product story. The primary flow is:

```text
Synthetic finance data -> bronze/silver/gold -> ML scores -> KPIs -> XAI drivers -> decision cards -> executive summary -> AI financial analyst
```

## Decision Card Schema

Each card includes:

- `title`
- `entity_type`
- `entity_id`
- `priority_level`
- `key_drivers`
- `evidence_metrics`
- `recommended_action`
- `business_impact`
- `confidence`
- `limitations`
- `source_references`

## Recommendation Families

- High-risk merchants: manual review, threshold comparison, temporary campaign pause.
- Anomalous transaction groups: cluster investigation, category monitoring, model retraining review.
- Campaign optimization: scale, controlled test, or pause based on conversion.
- Customer segments: retention and premium engagement prioritization.

## Explainability

The project uses lightweight XAI-style explanations:

- Model feature importance from the merchant risk model when available.
- Business-driver extraction from chargeback rate, dispute rate, fraud signal rate, cross-border activity, unusual transaction amount behavior, support case volume, high-priority support cases, and transaction velocity change.
- Evidence metrics are preserved on each decision card.

## Outputs

- `reports/decision_cards.json`
- `reports/xai_explanations.json`
- `reports/executive_summary.md`
- `reports/executive_summary.json`
