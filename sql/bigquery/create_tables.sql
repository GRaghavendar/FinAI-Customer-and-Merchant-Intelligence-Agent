-- Replace PROJECT_ID with your GCP project.
CREATE SCHEMA IF NOT EXISTS `PROJECT_ID.finai_bronze`;
CREATE SCHEMA IF NOT EXISTS `PROJECT_ID.finai_silver`;
CREATE SCHEMA IF NOT EXISTS `PROJECT_ID.finai_gold`;

CREATE OR REPLACE TABLE `PROJECT_ID.finai_silver.transactions` (
  transaction_id STRING,
  customer_id STRING,
  account_id STRING,
  merchant_id STRING,
  transaction_timestamp TIMESTAMP,
  transaction_amount NUMERIC,
  channel STRING,
  merchant_category STRING,
  authorization_status STRING,
  dispute_flag INT64,
  chargeback_flag INT64,
  fraud_signal INT64,
  unusual_amount_flag INT64,
  cross_border_flag INT64
);

CREATE OR REPLACE TABLE `PROJECT_ID.finai_silver.merchants` (
  merchant_id STRING,
  merchant_name_synthetic STRING,
  merchant_category STRING,
  region STRING,
  onboarding_date DATE,
  historical_dispute_rate FLOAT64,
  merchant_risk_tier STRING
);
