-- DuckDB local customer segment summary.
SELECT
  customer_segment,
  COUNT(*) AS customer_count,
  AVG(digital_engagement_score) AS avg_engagement,
  AVG(loyalty_score) AS avg_loyalty,
  AVG(conversion_rate) AS avg_conversion_rate
FROM read_parquet('data/gold/customer_engagement_features.parquet')
GROUP BY customer_segment
ORDER BY avg_conversion_rate DESC;
