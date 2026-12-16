# Vehicle Pricing Prediction Engine — CV pointers

**Title:** Vehicle Pricing Prediction Engine with Historical Activity Features

**Description:** Built a chronological vehicle-price modeling foundation with leakage-aware historical activity features and sparse categorical preprocessing.

- Evaluated a Ridge pricing pipeline on a 60-row deterministic fixture using time-ordered train/test partitions and MAE/RMSE/R² metrics.
- Derived age, mileage-per-year, log mileage and 30-day prior transaction activity features without using same-day or future records.
- Verified cleaning, historical feature boundaries, chronological data handling and evaluation metrics with 2 passing tests.

**Stack:** Python 3.11, pandas, NumPy, scikit-learn Ridge, XGBoost dependency, pytest.
