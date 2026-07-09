# Merchant Risk Review Policy

All merchant risk reviews use synthetic portfolio signals in this project. A merchant should be reviewed when chargeback rates, dispute rates, fraud signals, cross-border activity, sudden volume changes, or unresolved support cases exceed monitoring thresholds. Analysts should prioritize explainability, document evidence, and avoid using protected-class or real PII attributes.

Review cadence:
- High-risk merchants: weekly monitoring.
- Medium-risk merchants: monthly monitoring.
- Low-risk merchants: quarterly monitoring.

Escalation triggers include chargeback rate above 3%, fraud signal rate above 5%, unresolved critical cases, or rapid transaction amount growth without a known campaign or seasonality explanation.
