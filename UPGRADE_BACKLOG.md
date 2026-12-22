# Remaining upgrades

- SHAP explanations, MLflow tracking, served FastAPI model, dashboard and Docker are not implemented or verified.
- [x] Compare native CatBoost category treatment and bounded one-hot Ridge on the locked chronological evaluation; see `metrics_full_training.json` for matched 404,286-train/101,257-test results.
- Measure streaming request latency and run on a Windows laptop; current process RSS uses Linux resource counters.
