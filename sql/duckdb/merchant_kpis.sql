-- DuckDB local merchant KPI query.
SELECT
  merchant_id,
  merchant_category,
  COUNT(*) AS transaction_count,
  SUM(transaction_amount) AS total_amount,
  AVG(transaction_amount) AS avg_amount,
  AVG(dispute_flag) AS dispute_rate,
  AVG(chargeback_flag) AS chargeback_rate,
  AVG(fraud_signal) AS fraud_signal_rate
FROM read_parquet('data/silver/transactions.parquet')
GROUP BY merchant_id, merchant_category
ORDER BY chargeback_rate DESC, fraud_signal_rate DESC;
