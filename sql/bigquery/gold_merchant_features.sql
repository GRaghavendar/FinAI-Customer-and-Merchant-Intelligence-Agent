CREATE OR REPLACE TABLE `PROJECT_ID.finai_gold.merchant_risk_features` AS
SELECT
  m.merchant_id,
  m.merchant_name_synthetic,
  m.merchant_category,
  m.region,
  m.historical_dispute_rate,
  m.merchant_risk_tier,
  COUNT(t.transaction_id) AS transaction_count,
  SUM(t.transaction_amount) AS total_amount,
  AVG(t.transaction_amount) AS avg_amount,
  MAX(t.transaction_amount) AS max_amount,
  AVG(t.dispute_flag) AS dispute_rate,
  AVG(t.chargeback_flag) AS chargeback_rate,
  AVG(t.fraud_signal) AS fraud_signal_rate,
  AVG(t.unusual_amount_flag) AS unusual_amount_rate,
  AVG(t.cross_border_flag) AS cross_border_rate,
  CASE
    WHEN m.merchant_risk_tier = 'high'
      OR AVG(t.chargeback_flag) > 0.03
      OR AVG(t.fraud_signal) > 0.05
    THEN 1 ELSE 0
  END AS risk_label
FROM `PROJECT_ID.finai_silver.merchants` m
LEFT JOIN `PROJECT_ID.finai_silver.transactions` t
  ON m.merchant_id = t.merchant_id
GROUP BY
  m.merchant_id,
  m.merchant_name_synthetic,
  m.merchant_category,
  m.region,
  m.historical_dispute_rate,
  m.merchant_risk_tier;
