CREATE OR REPLACE VIEW `PROJECT_ID.finai_gold.risk_dashboard_view` AS
SELECT
  merchant_id,
  merchant_name_synthetic,
  merchant_category,
  region,
  transaction_count,
  total_amount,
  dispute_rate,
  chargeback_rate,
  fraud_signal_rate,
  unusual_amount_rate,
  cross_border_rate,
  risk_label
FROM `PROJECT_ID.finai_gold.merchant_risk_features`
ORDER BY risk_label DESC, chargeback_rate DESC, fraud_signal_rate DESC;
