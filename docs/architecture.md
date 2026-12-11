# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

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
- **Code:** `src/01_build_features.py` (PySpark + Feast sync), `feature_repo/features.py` (Feast definitions), `src/common/feast_utils.py` (chunked historical retrieval)

### 2.1 Rolling Window Definitions

Each employee has one row per calendar day in `T0` (`2026-01-01` – `2026-06-30`). Windows are partitioned by `emp_id`, ordered by `event_timestamp` and bounded by the **current row**:

```python
by_employee = Window.partitionBy("emp_id").orderBy("event_timestamp")
last_7  = by_employee.rowsBetween(-6, Window.currentRow)    # today + 6 previous days
last_30 = by_employee.rowsBetween(-29, Window.currentRow)   # today + 29 previous days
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

<!-- TODO: Summarize your model comparison from `notebooks/sandbox.ipynb` and your automated promotion rule in `src/02_train_model.py`. -->

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| LightGBM (Challenger) | `2026-05-15` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

- **Promotion Gate Logic:** <!-- TODO: Describe which metric decides promotion and how MlflowClient handles missing initial @champion -->

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

<!-- TODO: Document your findings when comparing T0 vs T1_normal and T0 vs T2_drift:
1. Observed PSI values, drifted feature share, and missing-value ratios for T1 vs T2.
2. Why `03_batch_inference.py` still succeeds without throwing an exception on T2, yet produces shifted predictions.
3. Recommended remediation steps (upstream DQ gate, retraining vs fixing upstream pipeline).
-->

| Batch | Dataset Drift Detected | Drifted Features Share | Prediction Drift PSI | `enps_score` Missing Ratio | Mean `daily_hours` | Mean Predicted Churn Prob |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |
| `T2_drift` | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> | <!-- TODO --> |

### Grafana Dashboard Screenshots

<!-- TODO: Save compressed PNG screenshots under `docs/images/` and link them below. -->
- **Healthy Batch (`T1_normal`):** `<!-- TODO: add screenshot link -->`
- **Drift & DQ Alert (`T2_drift`):** `<!-- TODO: add screenshot link -->`
