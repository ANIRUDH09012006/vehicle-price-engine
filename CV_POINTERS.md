# Vehicle Pricing Prediction Engine — CV pointers

**Title:** Vehicle Pricing Prediction Engine — Python, pandas, NumPy, scikit-learn, XGBoost, pytest

**Description:** Built a chronological vehicle-price modeling foundation with leakage-aware historical activity features and sparse categorical preprocessing.

- Processed 558,837 public vehicle-auction rows through the cleaning gate, retaining 558,799 records and excluding 38 invalid date/price rows.
- Implemented bounded 30-day historical activity features across the real dataset without same-day or future-record leakage.
- Verified preprocessing, historical-feature boundaries and chronological evaluation utilities with 2 passing tests.
- Recorded the full public four-model benchmark as resource-blocked after execution exited before artifacts; no unverified model accuracy is claimed.
