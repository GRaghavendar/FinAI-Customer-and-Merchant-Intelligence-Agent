# Model Card

Synthetic data only. These models are portfolio artifacts trained on generated customer, merchant, transaction, campaign, support-case, and policy-like data. They are not intended for production decisioning without real validation, governance, and human review.

## Merchant Risk Scoring
- Objective: prioritize merchants for risk review using disputes, chargebacks, fraud signals, transaction volatility, and support case indicators.
- Model: RandomForestClassifier
- ROC-AUC: 1.000
- F1: 0.986
- Important features: chargeback rate, dispute rate, fraud signal rate, support cases, unusual amount activity.

## Campaign Propensity
- Objective: estimate synthetic conversion likelihood by channel, offer, customer segment, and engagement behavior.
- Model: GradientBoostingClassifier
- ROC-AUC: 0.538
- F1: 0.000

## Transaction Anomaly Detection
- Objective: flag unusual transaction behavior for analyst review.
- Method: IsolationForest_when_sklearn_available_else_statistical_threshold
- Flagged anomaly rate: 4.01%

## Customer Segmentation
- Objective: cluster synthetic customers by engagement, loyalty, spending, and campaign response.
- Model: KMeans
- Cluster count: 5

## Limitations
- All data is synthetic and may not reflect real financial population dynamics.
- Scores are decision-support signals, not automated adverse-action decisions.
- Protected class attributes, real PII, PAN/card data, account secrets, and confidential records are intentionally excluded.
- Production use would require validation, bias testing, monitoring, access controls, and model governance review.
