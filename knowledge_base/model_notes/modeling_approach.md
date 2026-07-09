# Modeling Approach

The local project trains or simulates four model families:

- Merchant risk scoring with weighted risk features or RandomForest when scikit-learn is installed.
- Campaign propensity with historical-rate features or GradientBoosting when scikit-learn is installed.
- Transaction anomaly detection with statistical thresholds and an IsolationForest upgrade path.
- Customer segmentation with NumPy KMeans fallback and scikit-learn KMeans when available.

Every output is synthetic and intended for evidence-backed analyst workflows.
