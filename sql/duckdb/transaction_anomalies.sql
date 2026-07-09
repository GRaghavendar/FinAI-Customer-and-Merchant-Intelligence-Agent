-- DuckDB local transaction anomaly query.
SELECT
  merchant_category,
  COUNT(*) AS anomaly_count,
  AVG(transaction_amount) AS avg_amount,
  AVG(fraud_signal) AS fraud_signal_rate,
  AVG(cross_border_flag) AS cross_border_rate
FROM read_parquet('data/gold/transaction_anomaly_features.parquet')
WHERE anomaly_flag = 1
GROUP BY merchant_category
ORDER BY anomaly_count DESC;
