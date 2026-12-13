# Operations Runbook

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### 5.1 What each step produces & how long it takes (verified on the real R2 dataset)

| Step | Command | Output | Typical runtime |
| :--- | :--- | :--- | :---: |
| Features | `make build-features` | `s3://feast-offline/features/employee_churn_features.parquet`, Feast registry, Redis | ~1–2 min |
| Training | `make train` | MLflow runs (`logreg`, `lightgbm`) in `corptech-employee-churn`, `@champion` alias if the gate passes | ~4 min (3 min Feast join) |
| Inference | `make infer` | `data/predictions_T1_normal.parquet`, `data/predictions_T2_drift.parquet` (20,781 rows each) | ~30 s |
| Monitoring | `make monitor` | `reports/drift_T*.html`, Pushgateway metrics, `drift_runs` rows | ~1 min first run (scores `T0` once), then ~20 s |

`make train` also accepts extra options when run directly, e.g. `--cache-path data/feast_training_frame.parquet` (reuse the Feast training frame) or `--families lightgbm`. `src/04_drift_monitoring.py --no-push` only builds the HTML report.

### 5.2 Troubleshooting notes

- **Windows without GNU `make`:** use `.\scripts\run.ps1 -Task <task>`; it runs the identical `docker compose exec` commands. When calling `docker compose exec ... python /tmp/x.py` from **Git Bash**, set `MSYS_NO_PATHCONV=1`, otherwise Git Bash rewrites `/tmp/...` into a Windows path.
- **Feast historical retrieval runs out of memory:** the `file` (Dask) offline store joins every entity row with all feature rows of the employee before filtering. Always use `src.common.feast_utils.get_historical_features_chunked()` (already used by training) for large spines.
- **Feast S3 registry:** `feast -c feature_repo entities list` / `feature-views list` read `s3://feast-offline/registry/registry.db`; if they are empty, rerun `make build-features` (it calls `store.apply(...)`). Inside the container MinIO is `http://minio:9000`, not `localhost`.
- **`UntrustedTypesFoundException` when logging a model:** MLflow 3 stores scikit-learn models with `skops`. `src/02_train_model.py` passes `skops_trusted_types` derived from the fitted pipeline; keep that when adding new estimators.
- **`GitPython` "Bad git executable" warning** during training: harmless, the container has no `git` binary (`GIT_PYTHON_REFRESH=quiet` silences it).
- **Champion gate says "could not be re-scored":** the current champion's signature is incompatible with the new feature frame (e.g. after changing dtypes); the gate then falls back to the metrics stored as version tags.
- **Monitoring reference cache:** scored `T0` is cached as `data/reference_scored_raw_T0_train_v<version>.parquet`. A new champion version creates a new cache automatically; delete the files to force re-scoring.
- **Grafana alerts:** rules are provisioned from `infra/grafana/provisioning/alerting/drift_alerts.yml` (evaluated every 10 s) and use `max()` over every batch present in the Pushgateway. To show the healthy state again, remove the drifted group and wait ~30 s:
  ```bash
  curl -X DELETE http://localhost:9091/metrics/job/corptech_churn_drift/batch/T2_drift
  ```
  After editing provisioning files run `docker compose restart grafana`.
- **Reset monitoring history:** `docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c "TRUNCATE drift_runs RESTART IDENTITY;"`. Note: the timestamp column of `drift_runs` is `evaluated_at` (the query in `SANITY_CHECKS.md` uses `created_at`, which does not exist).
- **Port conflicts:** change the host ports in `.env` (`POSTGRES_PORT`, `MLFLOW_PORT`, `GRAFANA_PORT`, ...). Containers always talk to each other on the internal ports (`postgres:5432`, `mlflow:5000`, `pushgateway:9091`).
