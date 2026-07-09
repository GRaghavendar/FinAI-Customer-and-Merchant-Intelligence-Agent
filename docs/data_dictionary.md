# Data Dictionary

Synthetic data only. No real customer, bank, card, merchant, PII, PCI, or confidential information is included.

## Raw and Bronze Tables

### customers

| Column | Description |
|---|---|
| `customer_id` | Synthetic stable customer key |
| `customer_segment` | Synthetic segment label |
| `age_band` | Coarse age band, not a date of birth |
| `income_band` | Coarse income band |
| `state` | US state abbreviation generated synthetically |
| `tenure_months` | Synthetic relationship tenure |
| `digital_engagement_score` | 0 to 100 engagement indicator |
| `loyalty_score` | 0 to 100 loyalty indicator |
| `churn_risk_seed` | Synthetic risk seed used for simulation |
| `preferred_channel` | Preferred service or marketing channel |

### accounts

Synthetic account records keyed by `account_id`, linked to `customer_id`, with product type, open date, status, credit limit band, and risk tier.

### merchants

Synthetic merchant records keyed by `merchant_id`, with synthetic merchant name, category, region, onboarding date, historical dispute rate, and risk tier.

### transactions

Synthetic transaction records keyed by `transaction_id`, with customer, account, merchant, timestamp, amount, channel, category, authorization status, dispute, chargeback, fraud, unusual amount, and cross-border flags.

### campaigns

Synthetic marketing interactions keyed by `campaign_id`, with campaign name, customer, channel, offer type, send date, open, click, and conversion flags.

### support_cases

Synthetic support case records keyed by `case_id`, with customer, merchant, case type, priority, synthetic text, created date, resolution flag, and resolution days.

## Gold Tables

| Table | Purpose |
|---|---|
| `merchant_daily_kpis` | Daily transaction, dispute, chargeback, fraud, and approval metrics by merchant |
| `merchant_risk_features` | Merchant-level features and labels for risk scoring |
| `customer_engagement_features` | Customer behavioral, account, campaign, and engagement features |
| `transaction_anomaly_features` | Transaction-level anomaly features and scores |
| `campaign_performance_features` | Campaign conversion, open, and click performance by segment, channel, and offer |
| `executive_dashboard_metrics` | One-row leadership KPI snapshot |
| `merchant_risk_scores` | Model-generated merchant risk scores and bands |
| `campaign_propensity_scores` | Campaign conversion propensity scores |
| `transaction_anomaly_scores` | Anomaly detection outputs |
| `customer_segments` | Customer cluster labels |
| `customer_segment_summary` | Cluster-level business summary |
