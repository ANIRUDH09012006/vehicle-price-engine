# Status

Public vehicle auction source acquired and processed: 558,837 raw records, 558,799 retained, 38 invalid date/price rows excluded. A resource-bounded chronological benchmark completed with 50,000 training rows, 53,256 validation rows and 101,257 separate test rows. Median, Ridge, Random Forest and XGBoost were run sequentially with and without historical activity features; all metrics and per-model artifacts were persisted. Tests: 2/2. The full 404,286-row training partition remains intentionally unused for model fitting because the prior full-data attempt exceeded laptop resources.

Full-training follow-up verified for bounded Ridge, LightGBM and CatBoost using all 404,286 training rows. See metrics_full_training.json. Earlier subset benchmark retained.

Fresh Windows verification (Python 3.12.10): `.venv/Scripts/python.exe -m pytest -q` -> 7 passed, 1 skipped. This verifies the existing regression suite on Windows; no new model comparison is claimed from this run.

Backlog audit: the native CatBoost and bounded Ridge comparison is already implemented and recorded in `metrics_full_training.json` on the locked chronological split; no duplicate implementation was added.
