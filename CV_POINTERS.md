# Vehicle Pricing Prediction Engine — CV pointers

**Title:** Vehicle Pricing Prediction Engine — Python, pandas, NumPy, scikit-learn, XGBoost, pytest

**Description:** Built a chronological vehicle-price modeling foundation with leakage-aware historical activity features and sparse categorical preprocessing.

- Processed 558,837 public vehicle-auction rows, retaining 558,799 records after excluding 38 invalid date/price rows.
- Trained and compared Median, Ridge, Random Forest and XGBoost on 50,000 chronological training records against a separate 101,257-record test period, achieving best R² 0.7277.
- Reduced median-baseline MAE by 61.24% with Ridge using historical activity features, measured on the independent chronological test set.
- Benchmarked historical-activity ablation across all three ML models with one-thread sequential execution, persisting seven result rows and 2/2 verification tests.

## Full-training benchmark | Python, pandas, NumPy, scikit-learn, LightGBM, CatBoost

- Trained full-partition price models on 404,286 chronological auction records using bounded train-only categorical encoding.
- Reduced held-out MAE by 75.88% against a training-median baseline, reaching $1,770.58 across 101,257 auction records using lightgbm with history.
- Tested four prior-sale activity features through paired ablations across three full-data model families on a fixed chronological test period.
- Benchmarked the complete workflow on one CPU thread in 72.99 s at 918.06 MiB peak process RSS.
