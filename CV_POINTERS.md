# Vehicle Pricing Prediction Engine — CV pointers

**Title:** Vehicle Pricing Prediction Engine — Python, pandas, NumPy, scikit-learn, XGBoost, pytest

**Description:** Built a chronological vehicle-price modeling foundation with leakage-aware historical activity features and sparse categorical preprocessing.

- Processed 558,837 public vehicle-auction rows, retaining 558,799 records after excluding 38 invalid date/price rows.
- Trained and compared Median, Ridge, Random Forest and XGBoost on 50,000 chronological training records against a separate 101,257-record test period, achieving best R² 0.7277.
- Reduced median-baseline MAE by 61.24% with Ridge using historical activity features, measured on the independent chronological test set.
- Benchmarked historical-activity ablation across all three ML models with one-thread sequential execution, persisting seven result rows and 2/2 verification tests.
