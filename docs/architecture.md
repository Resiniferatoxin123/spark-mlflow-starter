# MLOps Architecture Design Document

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet` (single Parquet file, `211,051` rows × `21` columns, `1,200` employees)
- **Registry:** `s3://feast-offline/registry/registry.db`
- **Online Store:** Redis (`redis:6379`)
- **Rolling Features Implemented:** `avg_daily_hours_7d`, `avg_daily_hours_30d`, `overtime_days_7d`, `weekend_work_days_30d`, `avg_billable_ratio_30d`
- **Code:** `src/01_build_features.py` (PySpark + Feast sync), `feature_repo/features.py` (Feast definitions), `src/common/feast_utils.py` (chunked historical retrieval), `src/common/feature_engineering.py` (window logic shared with batch inference)

### 2.1 Rolling Window Definitions

Each employee has one row per calendar day in `T0` (`2026-01-01` – `2026-06-30`). Windows are partitioned by `emp_id`, ordered by `event_timestamp` and bounded by the **current row**:

```python
by_employee = Window.partitionBy("emp_id").orderBy("event_timestamp")
last_7 = by_employee.rowsBetween(-6, Window.currentRow)  # today + 6 previous days
last_30 = by_employee.rowsBetween(-29, Window.currentRow)  # today + 29 previous days
```

| Feature | Definition | Window | Type |
| :--- | :--- | :---: | :---: |
| `avg_daily_hours_7d` | `avg(daily_hours)` | 7 rows | `Float64` |
| `avg_daily_hours_30d` | `avg(daily_hours)` | 30 rows | `Float64` |
| `overtime_days_7d` | count of days with `daily_hours > 9.0` | 7 rows | `Int64` |
| `weekend_work_days_30d` | `sum(is_weekend_work)` | 30 rows | `Int64` |
| `avg_billable_ratio_30d` | `avg(billable_ratio)` | 30 rows | `Float64` |
| `created_timestamp` | `current_timestamp()` at build time | — | timestamp |

**Why this cannot leak future information:** the upper frame bound is `Window.currentRow` (offset `0`), so the value on day *t* is computed only from days ≤ *t* of the same employee. No row after *t* is ever inside the frame. The label `churned_within_30d` (which looks 30 days into the future) is **not** written to the feature table at all; it stays only in the entity spine used for training. The first 6 / 29 days of an employee use a shorter, partial window instead of looking ahead.

`rowsBetween` was chosen because the seeded data has exactly one row per employee per day (weekends included with `daily_hours = 0`), so *N* rows = *N* calendar days. If rows could be missing, `rangeBetween` over epoch seconds would be the safer choice.

**Verified by tests** (`tests/test_build_features.py`): values match an independent pandas `rolling()` reference, and changing `daily_hours` on day 20 does not change any feature on days 0–19. A deliberately broken window (`rowsBetween(-6, 3)`) makes both tests fail.

### 2.2 Feast Configuration (`feature_repo/features.py`)

| Object | Configuration |
| :--- | :--- |
| `Entity` | `name="emp_id"`, `join_keys=["emp_id"]`, `value_type=ValueType.STRING` |
| `FileSource` | `path=s3://feast-offline/features/employee_churn_features.parquet`, `timestamp_field="event_timestamp"`, `created_timestamp_column="created_timestamp"`, `s3_endpoint_override=http://minio:9000` |
| `FeatureView` | `name="employee_churn_features"`, `ttl=365 days`, `online=True`, 18 features: 5 rolling + 3 categorical (`department`, `seniority_level`, `work_mode`) + 10 numeric profile/survey (`compa_ratio`, `tenure_years`, `months_since_promotion`, `distance_km`, `daily_hours`, `enps_score`, `work_life_balance`, `compensation_fairness`, `manager_support`, `career_growth`) |

- `timestamp_field` tells Feast *when* a feature value became valid (the snapshot day).
- `created_timestamp_column` breaks ties if the same `(emp_id, event_timestamp)` is written more than once (the latest build wins).
- All timestamps are stored as tz-aware UTC (`timestamp[us, UTC]`); the Spark session runs with `spark.sql.session.timeZone=UTC`.

### 2.3 Point-in-Time Joins with `get_historical_features()`

For each row of the entity spine `(emp_id, event_timestamp)` Feast returns the feature row of the same `emp_id` with the **latest `event_timestamp` that is ≤ the spine timestamp** (and within the 365-day TTL). Training on `T0` therefore receives exactly the feature values that were known on the prediction day, never later ones.

Verification run by `src/01_build_features.py --verify-full` on the real R2 dataset:

| Check | Result |
| :--- | :--- |
| 2,000 sampled rows queried at their exact timestamps | values identical to the offline table |
| Same 2,000 rows queried **1 second earlier** | previous day's values returned (NULL on an employee's first day) → no future leakage |
| Full `T0` spine (211,051 rows) | 211,051 rows out, 0 NULL rolling features |
| `get_online_features` for `EMP_0001` (Redis) | 18 features returned, ~190 ms (first call) |
| `feast entities list` / `feast feature-views list` | `emp_id` / `employee_churn_features` (`AVAILABLE_ONLINE`) |

**Memory note:** the `file` (Dask) offline store first merges every spine row with *all* feature rows of the same employee and only then filters by timestamp (≈ rows × 180 per employee). For the full `T0` this is tens of millions of intermediate rows and runs out of memory, so `src/common/feast_utils.get_historical_features_chunked()` calls Feast in chunks of 25 employees. Semantics are unchanged because an employee's rows only ever join with that employee's features.

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

- **Code:** `notebooks/sandbox.ipynb` (exploration, MLflow experiment `corptech-employee-churn-sandbox`), `src/02_train_model.py` (production training, experiment `corptech-employee-churn`), `src/common/modeling.py` (shared helpers).
- **Training data:** labeled spine `(emp_id, event_timestamp, churned_within_30d)` from `T0` + all 18 features pulled with `FeatureStore.get_historical_features()` (point-in-time join, chunked per 50 employees).
- **Strict temporal split** (`--cutoff-date 2026-05-15`, never random):

| Split | Rule | Rows | Positives | Positive rate | Churned employees |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Train | `event_timestamp < 2026-05-15` | 158,434 | 2,246 | 1.42 % | 84 |
| Validation | `event_timestamp >= 2026-05-15` | 52,617 | 1,016 | 1.93 % | 50 |

- **Pipeline:** `ColumnTransformer` (numeric: `SimpleImputer(median)` [+ `StandardScaler` for LR]; categorical: `SimpleImputer(most_frequent)` + `OneHotEncoder(handle_unknown="ignore")`) → classifier. The imputer is what lets Milestone 3 score `T2` despite 15 % `NULL` `enps_score`.
- **Class imbalance:** `class_weight="balanced"` for both families + business-driven decision threshold.
- **Threshold tuning without validation leakage:** the threshold that maximises `business_profit_eur` is chosen on the **last 30 days of the training period** (inner chronological holdout, model fitted on the days before it). The model is then refit on the full training period and evaluated once on the untouched validation window. The chosen threshold is stored in the MLflow model metadata (`decision_threshold`) so inference does not need to know it.
- **Business profit:** `TP × 13,000 − FP × 2,000` EUR. Flagging pays off only when precision > 2,000 / 15,000 ≈ 13.3 %.

| Model | Temporal Split Cutoff | Threshold | Validation ROC-AUC | Validation PR-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: | ---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | 0.81 | **0.858** | 0.176 | 0.214 | 503,000 | No |
| LightGBM shallow (`num_leaves=15`, `min_child_samples=200`, 300 trees) | `2026-05-15` | 0.55 | 0.821 | 0.285 | 0.302 | 2,639,000 | v1 (first run, later replaced) |
| LightGBM fast (`learning_rate=0.1`, 100 trees) — notebook only | `2026-05-15` | 0.60 | 0.819 | 0.328 | 0.329 | 2,808,000 | — |
| **LightGBM (Challenger, production: `num_leaves=63`, `min_child_samples=20`, 500 trees)** | `2026-05-15` | 0.06 | 0.802 | **0.343** | **0.378** | **3,372,000** | **Yes — v2 `@champion`** |

**Why LightGBM wins although its ROC-AUC is lower:** ROC-AUC measures the ranking over *all* rows, but the business only acts on the top ~1–2 % of risk scores. There LightGBM is far more precise (precision 51 % vs 15 %, PR-AUC 0.34 vs 0.18); Logistic Regression flags 2,846 rows to catch 413 churn days, so intervention costs eat almost all of the savings (its profit is negative for every threshold below ~0.78). LightGBM's profit curve stays positive over almost the whole threshold range (see notebook), so it is also robust to threshold choice.

**Most important drivers (LightGBM gain):** `compa_ratio`, `months_since_promotion`, `enps_score`, `tenure_years`, `distance_km`, followed by the survey drivers. Rolling workload features (`avg_daily_hours_30d`, `avg_billable_ratio_30d`) contribute less.

**Logged to MLflow per run:** hyperparameters (`model__*`), feature list, split sizes, cutoff, threshold; metrics `roc_auc`, `pr_auc`, `f1`, `precision`, `recall`, `business_profit_eur`, TP/FP/FN; `plots/feature_importance_<family>.png` (+ CSV); the model with `signature = infer_signature(X, predict_proba(X))`, an input example and `pyfunc_predict_fn="predict_proba"`. Models are serialised with MLflow 3's default `skops` format (no arbitrary pickle code); the trusted-type list is derived from the fitted pipeline itself.

- **Promotion Gate Logic** (`champion_gate()` in `src/02_train_model.py`):
  1. Every run trains both families and picks the best challenger by `business_profit_eur` (ROC-AUC as tie-breaker).
  2. `MlflowClient().get_model_version_by_alias(model, "champion")`. If the alias does **not exist** (`MlflowException` → first deployment), the challenger is promoted directly.
  3. Otherwise the current champion is loaded via `models:/corptech_employee_churn@champion` and **re-scored on the same validation rows** with its own stored threshold, so both models are compared on identical data (if re-scoring is impossible, e.g. an incompatible schema, the metrics saved as version tags at promotion time are used).
  4. Only if the challenger earns **strictly more business profit** (equal profit → higher ROC-AUC) is it registered (`mlflow.register_model`), tagged (`model_family`, `decision_threshold`, metrics, `source_run_id`) and the alias moved with `MlflowClient().set_registered_model_alias(...)`. Otherwise nothing is registered and the run is tagged `champion_gate=rejected`.
  5. Observed behaviour: run 1 → v1 (shallow LightGBM, no champion yet); re-running the same configuration → `rejected` (equal profit); run with the tuned configuration → v1 re-scored at 2.64 M EUR vs 3.37 M EUR → **v2 promoted**.

![MLflow registry: v2 holds the @champion alias](images/mlflow_registry_champion.png)

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

### 4.1 Decoupled batch inference (`src/03_batch_inference.py`)

- Imports nothing from training code (verified by a unit test). The model is loaded only through `mlflow.pyfunc.load_model("models:/corptech_employee_churn@champion")`; the input columns and their types are taken from the registered **signature**, the decision threshold from the model **metadata**, the version from the alias.
- Rolling features are recomputed with the **same PySpark window code** as Milestone 1 (`src/common/feature_engineering.py`), avoiding training/serving skew. Only the incoming batch is used, so the first days of each employee use partial windows — exactly like the first days in the training table.
- Output (`data/predictions_T1_normal.parquet`, `data/predictions_T2_drift.parquet`, 20,781 rows each): keys, all raw monitored inputs, rolling features, `prediction` (0/1), `prediction_proba`, `decision_threshold`, `batch_name`, `model_uri`, `model_version`, `scored_at`. `T2` scores **without any exception**, 0 NaN predictions.

### 4.2 Monitoring design (`src/04_drift_monitoring.py`)

- **Reference** = full `T0` (`data/raw_T0_train.parquet`), **monitored columns** = the 16 raw input columns (3 categorical + 13 numeric), PSI everywhere (`DataDriftPreset(method="psi")`, per-column threshold 0.1), plus `ValueDrift("prediction_proba", psi)` and `MissingValueCount("enps_score")`. HTML: `reports/drift_<batch>.html`.
- **Reference predictions:** `T0` has no `prediction_proba`, so it is scored once with the same registry model that scored the batch (cached per model version in `data/`). Rows before the champion's `cutoff_date` (read from its MLflow run) are **masked**: those are in-sample predictions of the training rows, which are systematically more extreme. Without masking, even the healthy `T1` showed prediction PSI ≈ 0.30 (false alarm); against the out-of-sample reference it is 0.07. Evidently ignores the NaNs.
- **Drift rule** (`mlops_dataset_drift_detected = 1`) — any of:
  1. share of drifted columns `>= 0.3`;
  2. prediction PSI `>= 0.2`;
  3. any feature **not** in `EXPECTED_DRIFT_FEATURES` with PSI `>= 0.25` (the usual "significant shift" level).
  `tenure_years` and `months_since_promotion` are in `EXPECTED_DRIFT_FEATURES`: they grow deterministically with the calendar, so a later batch always differs from the January–June reference. Their PSI is still published and visible in Grafana, but does not page anyone. Rule 3 is needed because the champion relies little on workload features — a massive `daily_hours` shift moves predictions only slightly, so prediction drift alone would miss it.
- **Sinks:** Pushgateway (`job="corptech_churn_drift"`, `grouping_key={"batch": ...}`, metric names from `src/common/config.py`; per-feature `mlops_data_drift_psi` and `mlops_missing_value_ratio` for all 16 columns) and one row per run in `mlops_monitoring.drift_runs`.

### 4.3 Results (champion v2)

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | **No (STABLE)** | 0.125 (2 / 16) | 0.073 | 0.000 | 5.28 | 0.0019 |
| `T2_drift` | **Yes (DRIFT ALERT)** | 0.188 (3 / 16) | 0.089 | **0.150** (3,117 NULLs) | **7.40** | 0.0016 |

| Feature PSI vs `T0` | `T1_normal` | `T2_drift` | Interpretation |
| :--- | ---: | ---: | :--- |
| `daily_hours` | 0.0043 | **4.4115** | +40 % covariate shift (whole distribution moved) |
| `months_since_promotion` | 0.7051 | 0.7051 | expected calendar growth |
| `tenure_years` | 0.2331 | 0.2331 | expected calendar growth |
| `enps_score` (non-null values) | 0.0099 | 0.0109 | values unchanged — the problem is the missing 15 % |
| all other 12 columns | ≤ 0.012 | ≤ 0.012 | stable |

### 4.4 Diagnosis

1. **`T1_normal` is healthy.** Only the two calendar-driven columns drift; behaviour, compensation, survey answers and prediction distribution match the reference (prediction PSI 0.07 < 0.2). Status **STABLE**, no alert fires.
2. **`T2_drift` has two independent incidents:**
   - **Covariate shift:** `daily_hours` mean jumps from 5.28 to 7.40 h (×1.40), PSI 4.41 — e.g. a timesheet unit/rounding change upstream or a genuine overtime wave. Rolling workload features inherit it.
   - **Upstream data-quality bug:** 15 % of `enps_score` values are `NULL` (0 % in `T0`/`T1`) — the survey ingestion dropped answers. The *Upstream eNPS Missing Values Spike* alert (> 5 %) fires independently of the drift alert.
3. **Why `03_batch_inference.py` still succeeds on `T2`:** the sklearn pipeline's `SimpleImputer(strategy="median")` silently fills the missing `enps_score` with the training median, and tree models accept out-of-range `daily_hours` without error. The job is green, yet the predictions are biased: every imputed employee gets a "neutral" eNPS (`enps_score` is the 3rd most important feature), and mean predicted churn probability drops from 0.0019 to 0.0016 (−20 %, 70 instead of 95 flagged rows) — the model quietly becomes *less* alarmed exactly when the inputs became less trustworthy. Without monitoring this would go unnoticed until the 30-day labels arrive.
4. **Remediation:**
   - Fix the root cause upstream (survey ingestion; verify the timesheet hours unit) and **add a data-quality gate before scoring** (e.g. fail or quarantine a batch with > 5 % NULLs in key features, or a `daily_hours` mean outside the reference range) instead of relying on imputation.
   - Re-score the affected batch once the upstream data is repaired.
   - **Do not retrain on `T2`**: retraining on corrupted/shifted inputs would bake the bug into the model. Retrain only if the `daily_hours` shift is confirmed as a real behaviour change — and then only once fresh labels (30 days later) are available, with the promotion gate deciding whether the new model is better.

### Grafana Dashboard Screenshots

- **Healthy Batch (`T1_normal`):** status **STABLE**, PSI gauges low, 0 % missing `enps_score`; both alert rules **Normal**.
  ![T1_normal STABLE dashboard](images/grafana_T1_normal_stable.png)
  ![T1_normal alert rules normal](images/grafana_T1_alerts_normal.png)
- **Drift & DQ Alert (`T2_drift`):** status **DRIFT ALERT**, `enps_score` missing ratio 15 %; **Dataset Drift Detected** and **Upstream eNPS Missing Values Spike** both **Firing**.
  ![T2_drift DRIFT ALERT dashboard](images/grafana_T2_drift_alert.png)
  ![T2_drift alerts firing](images/grafana_T2_alerts_firing.png)

*(The alert rules evaluate `max()` over all batches currently in the Pushgateway, so the T1 screenshots were taken with only the `T1_normal` group pushed, the T2 screenshots after `T2_drift` was pushed.)*
