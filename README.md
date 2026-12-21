# Vehicle Pricing Prediction Engine
**Implementation specification v1.0 · Project 04 · repository: vehicle-price-engine**

## 1. Mind map and aim

```text
Vehicle auction records → data audit & cleaning → chronological split
  → vehicle age/mileage features → strictly historical market activity proxy
  ├─ median and market valuation reference
  ├─ Ridge regression + OneHotEncoder
  ├─ XGBoost without activity features
  └─ XGBoost with activity features
  → held-out MAE/RMSE/R² & error slices → local prediction/dashboard
```

Build a transparent, independent used-vehicle auction price model that tests whether vehicle attributes and historical market activity help valuation. The Capital One project in CV Pack p.236 reported 1.5 million data points, 50+ factors, 87% reported "accuracy" and 15% improvement via relative demand. It did not define accuracy, original demand feature or split. These are references, not guaranteed targets. Our primary metric is MAE (USD), secondary RMSE, R² and MedAPE. A regression R² of 0.87 is not the same as 87% classification accuracy. Relative error reduction against identical model with and without activity features is the real experiment.

## Execution contract for the coding agent (read before writing code)

You are the implementer, not the architect. Follow project-specific settings when they differ from a shared default. At the beginning of each coding session, inspect existing files and STATUS.md; preserve working code, run the next outstanding gate, and write all required source files rather than returning pseudocode. Use the exact public interfaces and artifacts listed below; if a spec requires a minor implementation detail not explicitly named, choose the simplest deterministic implementation that satisfies its tests and document the decision. Treat this document as the authoritative task specification. Implement the required MVP in the stated order. Do not silently change the dataset, split, metric, algorithm, requirements, or deliverable format. If a required source is inaccessible, implement and test the offline fixtures, mark the real-data stage BLOCKED, provide the exact acquisition instruction, and do not invent results. Do not ask for decisions already fixed here. Ask only for unavailable inputs, permission, or an incompatibility that cannot be resolved safely. Optional features are not release blockers and must not delay the core pipeline.

### Global constraints and engineering conventions

- Target a normal Windows 10/11 or Linux laptop, Python 3.11 (64-bit), CPU only, 4+ logical cores, approximately 8 GB RAM; C++ project uses C++17. No billing, credits, keys, commercial API, mandatory GPU, cloud deployment, or paid service. Internet is needed once for public data/dependency/model downloads; all subsequent processing works locally. Manual download is acceptable. Respect source licenses, attribution, and terms; no secret keys, scraped paywalls, or private company data.
- Default project directory is the exact slug in this spec. Each project is independently runnable, with its own virtual environment and Git repository. Never depend on another project being installed. Path handling with pathlib or std::filesystem; relative to repo root, not a hard-coded user's home path. UTF-8. On Windows execute commands in PowerShell; use quoted paths and python -m forms. Avoid admin privileges.
- Data policy: raw sources are immutable. Write derived data to data/processed or outputs only; gitignore .venv, raw/cache data, models/weights, generated large files, .env, and personal details. Keep compact fixtures, source manifest, code, config, tests, small example outputs. Do not redistribute third-party data/models unless license permits. No real personally identifying healthcare or customer data. Do not upload input data externally.
- Reproducibility: seed 42 unless stated otherwise. Store model parameters, row counts at every filter, data split definitions, SHA-256 inputs, code revision (or unknown), OS, CPU, RAM if known, dependency versions and wall-clock measurements. Save every run in outputs/runs/<run_id>/, with run_id UTC YYYYMMDDTHHMMSSZ plus a unique suffix. Do not overwrite prior run. JSON must be valid (no NaN/Infinity; use null). CSV headers stable. Numeric metrics include units and denominator.
- For Python use explicit typing of public functions, docstrings with inputs/outputs, logging, clear user-facing error and nonzero exit status on invalid data, bounded memory, zero silent exception handlers. Keep business logic out of UI; UI invokes functions or reads verified artifacts. All dependency installs stay in .venv. Commit requirements.txt (initial tested version set listed per project) and create requirements-lock.txt using python -m pip freeze after a working installation. If a compatible patch is needed, record the reason in CHANGELOG.md; don't silently change library algorithms.
- CPU default max four workers; avoid concurrent model jobs and oversubscription. Set OMP_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4, MKL_NUM_THREADS=4 before importing numeric packages if applicable (or use threadpoolctl); offer --threads 1..4. Free disk check before large download; no unlimited retries, huge model downloads or full-corpus RAM loading. Record actual resource usage/time; estimates are not claims.
- Every stage writes explicit artifacts. Validate schemas, ranges, foreign keys/duplicate rules where applicable; don't mix fixtures with real-data outputs. A test fixture may demonstrate logic only, never a CV-scale outcome. Distinguish run modes fixture, public_data, and synthetic_benchmark in run metadata and UI.
- For ML fit all preprocessing, feature selection, thresholds, scalers and models using training data only; validation selects configuration; test is held out, never used to optimize. Deduplicate or group BEFORE splitting where indicated. Report both successes and failures. Never tune data, labels, cherry-pick subsets or change the definition of a target to hit a CV number. Report realistic performance with baseline and uncertainty/limitations. No real-world operational cost or user-adoption claims from simulation.
- Use small numbered commits or progress checklist after each gate. Keep STATUS.md updated: phase, PASS/FAIL/BLOCKED, command run, output file, issue, next step. No placeholder code, unimplemented TODO in mandatory paths, fabricated log output, or claiming a test ran when it did not. A blocked data download does not excuse missing fixture tests.

### Standard report contract

Create outputs/runs/<run_id>/manifest.json with at least:
```json
{"run_id":"20261216T120000Z-a1","project":"PROJECT_SLUG","mode":"fixture","seed":42,"started_at_utc":"2026-12-16T12:00:00Z","sources":[{"path":"data/raw/input.csv","sha256":"<computed>","rows":null,"url":"<source>","license":"<verified or unknown>"}],"config":{},"environment":{"python_or_compiler":"<actual>","platform":"<actual>","cpu":"<actual>","threads":4},"status":"PASS|FAIL|BLOCKED"}
```
Create metrics.json, report.md, and any project-specific tables/charts. metrics.json includes actual numeric metrics, metric definition, baseline, sample sizes, split/mode, and whether benchmark target was met (true/false/null). report.md summarizes scope, method, preprocessing, metrics/baselines, checks, failure cases, hardware, elapsed time and limitations, with source attribution. cv_evidence.md includes one to three one-line XYZ bullets (Accomplished X, measured by Y, by doing Z), matched to artifact/metric keys. Only produce achievement language for successfully measured independent runs; otherwise mark as TARGET / NOT YET VERIFIED. The original CV numbers are reference benchmarks only. Do not assert a prior internship, organization deployment or savings.

### Mandatory completion sequence

1. Create repository tree, README with setup/commands, config, .gitignore, STATUS.md, small deterministic fixtures; implement testable modules before UI.
2. Write tests for normal + edge cases before/alongside module implementation; run fixture tests and fix regressions.
3. Implement data adapter and schema checks; acquire real public data where required, generate manifest, validate counts. If source absent, continue fixture development but mark the corresponding experiment blocked.
4. Implement reference/baseline then improved approach; run verification gate; save raw metrics and charts.
5. Connect UI only to tested interfaces; test empty input/error states, restart persistence, and sample workflow. No UI hard-coded figures.
6. Run complete command suite from clean checkout/environment; generate results and evidence; report exact commands, failures, and limitations. No success claim based solely on compiling or model fit.

**Python setup** (omit for C++): `python -m venv .venv`; Windows PowerShell `.\.venv\Scripts\Activate.ps1` or run `.\.venv\Scripts\python.exe` directly; Linux/macOS `source .venv/bin/activate`; `python -m pip install -r requirements.txt`; `python -m pytest -q`. UI via `python -m streamlit run app.py --server.address 127.0.0.1`. Do not expose the local server publicly.



## 2. Fixed technical stack

Python 3.11, pandas==2.2.3, numpy==1.26.4, scipy==1.13.1, scikit-learn==1.5.2, xgboost==2.1.3, joblib==1.4.2, streamlit==1.40.2, plotly==5.24.1, pytest==8.3.4. Standard pathlib, hashlib, json, argparse. Use CPU tree_method="hist", n_jobs<=4. Never require GPU, cloud training, live vehicle data, scraping, APIs, or paid software. Feature table may contain up to 550k rows. Process CSV chunks of <=100k for audit, use selected columns only, categorical/compact integer types when valid, sparse one-hot for model. Cap train rows by default at 150,000 selected deterministically from train, use full validation/test up to 100k each (if larger, deterministic sample and record). --max-train-rows 0 enables all rows on sufficient RAM. Count analysis rows, model training rows and test rows separately. No huge dense one-hot matrix.

## 3. Dataset and precise data contract

Primary [Vehicle Sales Data](https://www.kaggle.com/datasets/syedanwarafridi/vehicle-sales-data). User downloads CSV from dataset source, reads license/terms, stores data/raw/car_prices.csv. Nominally 558,837 rows; confirm actual count; Kaggle manual free account if required, no API credentials in project. Keep local snapshot only; do not redownload every run. Expected columns (case-insensitive lower):
year, make, model, trim, body, transmission, vin, state, condition, odometer, color, interior, seller, mmr, sellingprice, saledate.
Validate actual header; map using config values exactly; required year/make/model/state/odometer/sellingprice/saledate; condition/trim/body/transmission/color/interior/mmr optional if absent report. No fabricated columns. Record actual license, checksum, currency (USD if documented), mileage units, year. If dataset unavailable, generate deterministic 2,000-row synthetic fixture with hidden age/mileage/make/condition + noise price function, never use for real benchmark. Include deliberate malformed date, duplicate VIN/date, missing categories, outlier, future sale and heldout unknown category to test.

Data normalization:
1. Load selected columns per chunk, normalize headers lower/strip; keep raw row_id. String normalize strip/casefold, missing categorical -> "__UNKNOWN__". VIN retained only for duplicate/check groups, not feature; seller excluded (seller leakage/sparse high cardinality). Do not log identifiers.
2. Timestamp: source often has string day-of-week/date/time GMT offset. pandas.to_datetime(..., format="mixed", utc=True,errors="coerce") and validate; canonical UTC sale_day normalized to day. Reject unparseable timestamps and invalid/nonpositive sellingprice (not imputed). Dedup exact rows or (normalized VIN, timestamp, seller) if conflicting prices quarantine group; if VIN absent dedup on full row digest. Keep audit by reason in cleaning_report.csv.
3. Year integer valid 1900..sale_year+1, if invalid -> missing; vehicle age max(0,sale_year-year) for accepted future model year; missing age imputed train median. Odometer negative -> missing; condition parse numeric, document observed range before applying; set negative and implausible >50 to missing (source scale verify); no price-based outlier trimming on test. For training optionally report sensitivity without ultra-high prices, not primary. mmr <=0 -> missing. Use actual sellingprice in USD target; no scaling as accuracy.
4. Derive age, mileage_per_year=odometer/max(age,1), log1p_odometer, make_model = make + "::" + model, vehicle condition, sale_month, sale_year; category string types, missing numeric np.nan. Use feature_columns list persisted. No VIN, seller, sellingprice, price-derived historical feature, post-sale info, final sale timestamp beyond known sale day; MMR separate experiment.

## 4. File structure and config

```text
vehicle-price-engine/
 README.md STATUS.md requirements.txt config.json .gitignore
 data/raw/ data/processed/ tests/fixtures/
 src/__init__.py
 src/io.py src/clean.py src/split.py
 src/features.py          # calendar history + static features
 src/models.py            # reference and sklearn/xgb pipelines
 src/evaluate.py          # metrics/slices/ablation
 src/predict.py           # single row validation and inference
 src/report.py src/cli.py
 app.py docs/theory.md docs/data_dictionary.md
 tests/test_clean.py test_split.py test_features.py test_models.py test_evaluate.py test_predict.py
 outputs/runs/<id>/
```
config.json:
```json
{"seed":42,"train_fraction":0.6,"validation_fraction":0.2,"history_days":30,"max_train_rows":150000,"max_eval_rows":100000,"onehot_min_frequency":10,"ridge_alpha":10.0,"xgb":{"n_estimators":300,"max_depth":6,"learning_rate":0.08,"subsample":0.8,"colsample_bytree":0.8,"reg_lambda":2.0,"min_child_weight":5,"tree_method":"hist","n_jobs":4,"random_state":42,"objective":"reg:squarederror"},"thresholds":{"target_r2":0.87,"target_mae_relative_reduction_pct":15.0}}
```

## 5. Exact execution phases

### Gate A — cleaning, EDA, time split

load_raw(path)-> iterator DataFrames; clean(rows)-> (clean_df, audit); write parquet only if additional dependency explicitly installed, otherwise compressed CSV (.csv.gz), dtype schema JSON. EDA report: rows and nonnull counts, missing % by feature, price histogram/log-price, median price by age and make (top 15 by volume), odometer vs price sampled scatter (seed, <=10k), sale counts by month/state, outliers, duplicate stats. EDA is descriptive, training choices fixed below. Do not impose price thresholds based on test distribution. Split by unique sale_day ordered (calendar cutoffs chosen from quantile of days, approx 60/20/20; no date overlaps), split.csv row_id/split/day, use all chronology for known sales counts only. If VIN appears across split, keep original chronological records but flag and primary evaluation excludes validation/test rows whose exact VIN seen earlier (note scope and counts); no train label leakage. Fail if fewer than 3 dates, empty splits, no train data; fixture dates distributed enough. Store cutoffs. Use random sampling fixed seed within train after split if above cap; preserve all prior chronological events for market history aggregator, not labels.

### Gate B — fixed historical market activity proxy (key novelty)

Define group = (make,model,state); counts of **observed completed transactions**, not actual buyer intent or total unsold inventory. For prediction on day d:
- C_group(d) = number of accepted previous sales in that group with sale_day in [d-30 days, d). NEVER include same day or future sales.
- C_state(d) = number of accepted previous sales in state in identical window.
- activity_share = C_group / C_state if C_state>0 else 0.
- log_group_volume = log1p(C_group); log_state_volume=log1p(C_state); history_available = int(C_state>0).
This is a sales activity proxy confounded by supply, not true relative demand. Do not claim it duplicates original proprietary feature. Predictors use only prior observable completed sale metadata, no sold prices. Evaluation simulates daily batch predictions after all prior day's sale activity available, including preceding validation/test days' sales metadata only; clearly state online evaluation assumption. No test labels or full-period group counts. Also report optional frozen-train history sensitivity to demonstrate if daily updates unavailable.

Implement efficient function make_history_features(clean_df, days=30)-> DataFrame keyed row_id. Aggregate counts by group/day and state/day (groupby.size), sorted dates. For each group, maintain deque[(date,count)], running sum, expel entries where date < current_day-30d, emit count BEFORE adding current day. Repeat state aggregator. Merge via left join on keys + day with validate="many_to_one" (before merge assert uniqueness); fill unseen with 0. For inference for a new supplied date d>latest observed date, compute from saved day-level history counts restricted to [d-30,d); do not fabricate future market counts. If date <= latest, filter strictly <d. Write history_group_day.csv.gz, history_state_day.csv.gz, bounds metadata. Tests use hand calculation dates Jan1/Jan2/Jan31/Feb1 including boundary, same-day and future changes invariant. Show example in docs.

### Gate C — models and consistent features

Feature sets:
- Base numeric: age, odometer, log1p_odometer, mileage_per_year, condition, sale_month, sale_year.
- Base categoricals: make, model, make_model, trim, body, transmission, state, color, interior (only available as manifest; add missing columns as unknown if optional missing).
- Extended = base + activity_share, log_group_volume, log_state_volume, history_available.
- MMR separate optional numeric feature, valuation may embed market knowledge and timing unknown; report MMR alone on rows nonmissing and model-with-MMR separate. Primary no-MMR experiment. Never set mmr=actual sellingprice or use it to manufacture performance.

For each model own ColumnTransformer fit train only:
numeric SimpleImputer(strategy="median", add_indicator=True); Ridge also StandardScaler(with_mean=False); categorical SimpleImputer(strategy="constant", fill_value="__UNKNOWN__") then OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=True,dtype=np.float32). ColumnTransformer(sparse_threshold=1.0); do not convert high-dimensional to dense. Ensure known feature order and missing columns policy. Numeric missing all train: keep_empty_features=True or explicit drop consistently documented. Use median baseline train-only (DummyRegressor(strategy="median")). Ridge(alpha=10,solver="lsqr"). XGBRegressor as config, use nonnegative predictions clipped at 0 consistently for all models before metrics, track clipping count. Same training rows/validation/test and model params for XGB Base and XGB Extended; difference isolates features. Fixed 300 trees, no test-based optimization. Optional tuning only validation with predetermined candidates depth [4,6,8], n_estimators [200,300] capped CPU time; if tuning, report separately and both base/extended identical tuning protocol. Main result fixed. For xgb sparse matrices, note implicit absent one-hot/zero values treated as missing; don't silently densify. Keep validation and test evaluation in separate outputs; record actual fit and prediction durations using perf_counter.

Persist locally trusted joblib Pipeline(s) incl preprocessors (test predict round trip same within tolerance), column contract, market history, model metadata, train median. Use predefined best deployed model selected by lowest validation MAE among Ridge, XGB Base, XGB Extended (not test). If all models fail or no data, do not deploy. Never change base metrics to favor extended. Inference predict_vehicle(payload)-> predicted USD, model_id, features/derived activity, missing fields warning, supported sale day/time range; validate make/year/mileage/condition, no target input. A future date outside historical activity window returns proxy zeros plus warning, not promise accurate live valuation.

### Gate D — evaluation and plots

For each split/model:
- MAE = mean(abs(y-yhat)) USD; RMSE sqrt(mean((y-yhat)^2)); R² = 1-SSE/SST, null if target constant; may be negative.
- MedAPE = median(abs(y-yhat)/y)*100 for positive targets, percent; optionally proportion within 10% and 20% of actual, clearly defined (not "accuracy" silently).
- Relative MAE improvement = 100*(MAE_xgb_base - MAE_xgb_extended)/MAE_xgb_base; if base zero, null. Negative result valid. Compare 15% target vs measured error reduction, original metric differs.
- Residuals signed yhat-y; error by vehicle age groups [0..2,3..5,6..10,11+], brand top ten train-volume, price quartile boundaries learned train, state top ten; each support; suppress slices with <30 rows. Plot actual-vs-pred (sample 5k), residual distribution, MAE grouped, baseline table, activity ablation. Optional permutation importance on validation subset 2,000 rows, seed42, 3 repeats using neg_mean_absolute_error; not causal effect.
- For MMR compare identical subset of test rows with valid MMR (baseline direct MMR vs models; support explicitly). Avoid pricing guarantee based on historical auction market.
Write prediction CSV with row_id,split,actual_usd,prediction_usd,model,error,activity_share; metrics_by_model.csv; slice_metrics.csv; feature_schema.json; chronology.json; fit_times.csv; model files, charts/data, manifest/checklists.

### Gate E — Streamlit local UI

Page 1 dataset audit and EDA. Page 2 Model comparison (validation/test separately, MAE/RMSE/USD, R² not percent accuracy), relative activity ablation; actual versus predicted + error slices. Page 3 prediction form: sale date, make/model/trim, year, odometer, condition, state, other categories, optional MMR only when dedicated model selected. Defaults from train metadata; display prediction + held-out residual context (not calibrated CI), activity computed from history, model limitations. Do not ask for customer PII, VIN, actual sellingprice. Read saved artifacts only; no fit on refresh. Show model not available and training command if blocked. Optional editable Excel export of aggregated results, no paid dependency.

## 6. Commands, gates, tests

```bash
python -m src.cli fixture --out tests/fixtures/generated
python -m src.cli run --mode fixture --input tests/fixtures/generated/car_prices.csv
python -m src.cli run --mode public_data --input data/raw/car_prices.csv --config config.json
python -m pytest -q
python -m streamlit run app.py --server.address 127.0.0.1
```

Use argparse run orchestrator with --max-train-rows, --threads. Report missing raw data as BLOCKED. Test matrix:
- reject negative price/date parse errors, dedup conflicting same VIN key, preserve row alignment; check missing/unknown categories.
- Chronological split no shared dates, validation/test never used to fit scaler, vocabulary, imputer, hyperparams. Repeat VIN filtered as defined.
- 30-day history hand fixture, same-day excluded, future rows cannot affect earlier features, prior prices changed do not affect feature, group/state merges preserve row count; unknown group returns zero.
- Sparse transform shape, no target/seller/VIN columns; unseen categories don't crash, finite nonnegative predictions; saved model round-trip.
- Metric formulas with known y/pred arrays including zero-denom R²; ablation same rows; MMR missing subset.
- End-to-end fixture artifacts, schema and counts coherent, prediction form works with empty/invalid inputs. Use smaller xgb config for tests (10 trees, same estimators), never report fixture numbers as public results.

## 7. Evidence and interview rationale

"Used-car auction pricing depends on vehicle characteristics and market activity. I investigated how much predictive power a strictly historical sales-share proxy contributes beyond conventional regression features." CV only after run: "Analyzed [N] auction records and trained a CPU-based XGBoost valuation model achieving held-out MAE $[M] and R² [R]." "Reduced MAE by [P]% vs identical attribute-only XGBoost by adding leakage-safe 30-day market activity features." If no improvement report ablation honestly; do not claim 15% or 87% unless exact corresponding metric measured. Original 1.5M data points could be cells, not vehicle records. Interview study: data leakage, chronology and repeat VIN, one-hot encoding, ridge, gradient boosting and regularization, MAE/RMSE/R², sales volume vs demand, MMR leakage, drift, error slices, feature ablation. No pricing/investment guarantee.


## Verified full-partition follow-up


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

### Served full-training model

Create a trusted local artifact using the same LightGBM and categorical
encoder as the full benchmark. The artifact also contains aggregate observed
auction counts for exact prior-30-day features. Keep training inputs and
artifacts local. A joblib file can execute code during loading, so use
artifacts generated in this checkout.

```bash
python -m pip install -r requirements-full-benchmark.txt -r requirements-serving.txt
mkdir -p outputs
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m src.full_benchmark --source data/raw/car_prices.csv --out outputs/replay.json --bundle outputs/pricing.joblib
VEHICLE_BUNDLE=outputs/pricing.joblib python -m uvicorn src.api:create_app --factory --host 127.0.0.1 --port 8035
```

POST the same JSON to `/predict` and `/explain`.

```json
{"saledate":"2015-06-01","year":2012,"odometer":45000,"condition":35,"make":"Ford","model":"Focus","state":"ca"}
```

An estimate requires coverage of all thirty preceding date buckets in the
loaded snapshot. Requests never add observations. For June 1, historical
counts include May 2 through May 31. TreeSHAP contributions use USD and
add to the unrounded prediction with the baseline. To log the replay,
save that JSON as `outputs/example.json` and run

```bash
python -m pip install mlflow-skinny==2.22.0
python -m src.track_replay --bundle outputs/pricing.joblib --metrics outputs/replay.json --example outputs/example.json --tracking outputs/mlruns
```

The image installs only serving dependencies. Mount a readable local bundle
at `/artifacts/pricing.joblib` and publish the port on loopback.

```bash
docker build -t vehicle-price-cv .
docker run --rm -p 127.0.0.1:8035:8000 -v "$PWD/outputs/pricing.joblib:/artifacts/pricing.joblib:ro" vehicle-price-cv
```

The image runs as UID 10001. Set an appropriate read permission on a local
copy of the bundle before mounting it.

### Vehicle estimate dashboard

Run the local API at http://127.0.0.1:8035, then start the dashboard.

```bash
python -m pip install -r requirements-dashboard.txt
VEHICLE_METRICS=outputs/replay.json python -m streamlit run app.py --server.address 127.0.0.1
```

Enter an auction date that has 30 days of prior data in the mounted bundle.
The dashboard calls the same prediction and TreeSHAP endpoints and displays
aggregate holdout MAE by age, odometer and state. Previous benchmark JSON
files still show the overall comparison. Regenerate them for slices.
