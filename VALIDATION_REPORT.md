# Validation report

The public raw archive was acquired locally from [Mohammadshadab1/car-sales-data-cleaning-550k](https://github.com/Mohammadshadab1/car-sales-data-cleaning-550k). The file contains 558,837 rows and 16 input columns. The existing cleaning pipeline executed on all rows: 558,799 records were retained and 38 were excluded for invalid date or non-positive price. The optimized historical activity implementation passed the existing tests; the full suite is 2/2.

The resource-bounded public benchmark completed without restarting the expensive full-data fit. All 558,799 cleaned records were retained for chronological partitioning; 50,000 earliest training records were used for fitting, with 53,256 validation records and a separate 101,257-record test period. Models ran sequentially with one thread and limited complexity. Median baseline MAE was $7,992.75. Ridge, Random Forest and XGBoost with historical activity achieved test MAE/RMSE/R² of $3,098.38/$5,610.11/0.7099, $3,344.83/$5,436.07/0.7277 and $3,397.94/$5,629.64/0.7079. Corresponding MAE reductions versus median were 61.24%, 58.15% and 57.49%. Without historical activity, results were Ridge $3,093.19/$5,627.09/0.7082, Random Forest $3,332.83/$5,437.16/0.7275 and XGBoost $3,394.20/$5,619.46/0.7090; each result was saved immediately after evaluation.

## Full-training follow-up (Linux CPU)

Median, bounded ordinal Ridge, LightGBM and CatBoost evaluated with a strictly chronological 404,286/53,256/101,257 date split. Validation is reserved separately; LightGBM leaves selected via two expanding pre-test folds inside training only. Final predictions use a fixed historical feature scheme and batch scoring of the held-out test. Histories update using strictly prior dates; they measure auction activity, not causal market demand. Bounded categorical codes are fitted on training only; LightGBM receives categorical indices, while CatBoost and Ridge treat codes as numeric. Input excludes VIN, seller and market reference valuation.

- Trained full-partition price models on 404,286 chronological auction records using bounded train-only categorical encoding.
- Reduced held-out MAE by 75.88% against a training-median baseline, reaching $1,770.58 across 101,257 auction records using lightgbm with history.
- Tested four prior-sale activity features through paired ablations across three full-data model families on a fixed chronological test period.
- Benchmarked the complete workflow on one CPU thread in 72.99 s at 918.06 MiB peak process RSS.

See [metrics and source SHA-256](metrics_full_training.json) and [model benchmark table](benchmark_full_training.csv). Model timings exclude ETL; end-to-end includes two-fold tuning and all ablations, excluding any network download. Batch prediction timing is not API latency. Holdout MAE comparison is descriptive, not a configuration selection step. 4/4 regression tests passed. Prior smaller training benchmark remains in metrics.json. Runtime may vary by CPU.

```bash
python -m pip install -r requirements-full-benchmark.txt
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m src.full_benchmark --source data/raw/car_prices.csv --out /tmp/full-training.json
python -m pytest -q
```

Matched LightGBM ablation: prior activity lowered MAE from $1,792.10 to $1,770.58 (1.20%), while RMSE increased from $3,295.10 to $3,298.80. CatBoost MAE worsened with activity, so the effect is model- and metric-dependent. Possible repeat listings across time were not grouped by VIN; this is chronological generalization, not an unseen-VIN guarantee.

## Cloud replay

The official Kaggle archive reproduced 558,837 raw rows and chronological
partitions of 404,286 training, 53,256 validation and 101,257 test records.
The source SHA-256 matched the prior full benchmark. LightGBM with prior
activity again achieved $1,770.58 MAE versus $7,340.94 for the train median,
a 75.88% reduction. Its test R² was 0.89971.

The saved encoder and model gave a $14,580.15 estimate for the documented
sample request. Five tests passed, including exact parity between online
and offline feature vectors with strictly prior observed auctions. The
real trained model's TreeSHAP explanation reconstructed its prediction.
Local MLflow recorded and reloaded the metrics and model digest. The
Dockerfile is included. The first image build ran out of disk before
dependency installation, so container runtime remains unverified.

The 50,000-training-row main-branch Random Forest benchmark was replayed
independently and reproduced 0.7276553546 R² on 101,257 test rows. The
full-training LightGBM and the bounded Random Forest are distinct experiments.

The container image was built successfully after reducing duplicate
filesystem layers and supplying the cloud proxy CA as a BuildKit secret.
The image ID was `sha256:ae6b3b11f550435989ceb6e1370f2125e1f83b2d4f8ff21d15f8f9216e558dbd`.
The rootless VFS Docker daemon ran out of space while copying the image
into a writable container. The HTTP prediction and TreeSHAP replay above
were verified in the host Python environment. Container start and restart
remain pending on a runner with sufficient Docker storage.

The CI workflow completed successfully on GitHub Actions using a synthetic
auction fixture. It built the Docker image, served an estimate and checked
TreeSHAP additivity through HTTP, restarted the container, and verified
the same estimate afterward. See the
[passing GitHub Actions run](https://github.com/ANIRUDH09012006/vehicle-price-engine/actions/runs/50868570690).
The real trained model was separately verified on the host as described above.

The Streamlit dashboard was checked against the real local pricing API.
The documented sample returned $14,580.15 and displayed the same model's
TreeSHAP explanation. A replay of the saved full-training bundle matched
the benchmark MAE and produced age, mileage and state slices. Each slice
view accounted for all 101,257 held-out auctions and exposes group sizes.

The full benchmark's optional peak-memory reading now uses a platform
adapter. Two focused tests passed on Linux, including a simulated missing
`resource` module. On a platform without that Unix module, the benchmark
records `null` for peak RSS and continues. This portability change has not
been executed on Windows, and no Windows resource or laptop timing claim is
made from the Linux check.

The read-only VIN overlap audit used the same source digest as the full
benchmark (`32ba3ce51664e6a12c0c927ed193b41e3c4743fdf18bc0317389892aed27f556`)
and reproduced its 404,286/53,256/101,257 chronological split. Among
101,257 test auctions, 632 had a VIN seen in training, 453 had one seen in
validation, and three were seen in both. The union is 1,082 test auctions
(about 1.07%). VIN is explicitly excluded from model inputs. This audit
documents repeat vehicles across periods; it does not alter the original
holdout score or establish that their other features were independent.
Run `python -m src.vin_audit --source data/raw/car_prices.csv --out outputs/vin-overlap.json`
to regenerate counts without exporting individual VINs. The fixture audit
test passed.
