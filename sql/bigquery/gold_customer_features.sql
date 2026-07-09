CREATE OR REPLACE TABLE `PROJECT_ID.finai_gold.customer_engagement_features` AS
SELECT
  c.customer_id,
  c.customer_segment,
  c.age_band,
  c.income_band,
  c.state,
  c.tenure_months,
  c.digital_engagement_score,
  c.loyalty_score,
  c.preferred_channel,
  COUNT(DISTINCT a.account_id) AS account_count,
  COUNT(DISTINCT t.transaction_id) AS transaction_count,
  SUM(t.transaction_amount) AS total_spend,
  AVG(t.transaction_amount) AS avg_transaction_amount,
  COUNT(DISTINCT cp.campaign_id) AS campaign_count,
  AVG(cp.opened_flag) AS open_rate,
  AVG(cp.clicked_flag) AS click_rate,
  AVG(cp.converted_flag) AS conversion_rate
FROM `PROJECT_ID.finai_silver.customers` c
LEFT JOIN `PROJECT_ID.finai_silver.accounts` a
  ON c.customer_id = a.customer_id
LEFT JOIN `PROJECT_ID.finai_silver.transactions` t
  ON c.customer_id = t.customer_id
LEFT JOIN `PROJECT_ID.finai_silver.campaigns` cp
  ON c.customer_id = cp.customer_id
GROUP BY
  c.customer_id,
  c.customer_segment,
  c.age_band,
  c.income_band,
  c.state,
  c.tenure_months,
  c.digital_engagement_score,
  c.loyalty_score,
  c.preferred_channel;
