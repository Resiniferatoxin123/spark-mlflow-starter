# CorpTech Employee Churn — Spark & MLOps Stack (Starter)

Student starter repository for the **End-to-End MLOps with Apache Spark, Feast, MLflow, Evidently, Prometheus & Grafana** course project. This project extends the **CorpTech Consulting Employee Churn** domain from [`spark-lakehouse-starter`](https://github.com/smoothgrinder/spark-lakehouse-starter) into a full production ML lifecycle.

- **Assignment Specification:** [`docs/STUDENT_ASSIGNMENT.md`](./docs/STUDENT_ASSIGNMENT.md)
- **Sanity Checks & Checkpoints:** [`docs/SANITY_CHECKS.md`](./docs/SANITY_CHECKS.md)
- **Architecture Design Template (Student Deliverable):** [`docs/architecture.md`](./docs/architecture.md)
- **Operations Runbook (Student Deliverable):** [`docs/runbook.md`](./docs/runbook.md)

---

## Local Stack Architecture

| Component | Technology | Purpose | Local URL / Port |
| :--- | :--- | :--- | :--- |
| **Compute & Lab** | PySpark 3.5.5 + JupyterLab | Feature engineering, training, batch scoring | [`http://localhost:8888`](http://localhost:8888) *(Spark UI: `:4040`)* |
| **Object Storage** | MinIO (S3-compatible) | Offline Feature Store (`feast-offline`) & MLflow artifacts (`mlflow`) | [`http://localhost:9001`](http://localhost:9001) *(`minioadmin` / `minioadmin`)* |
| **Feature Store** | Feast (`file` + MinIO + Redis) | Point-in-time joins, feature registry, online cache | Redis `localhost:6379` |
| **Model Registry** | MLflow 3.18.1 + Postgres | Experiment tracking, signatures, `@champion` alias | [`http://localhost:5000`](http://localhost:5000) |
| **Metrics Sink** | Prometheus + Pushgateway | Batch drift gauge ingestion & scraping | [`http://localhost:9090`](http://localhost:9090) *(Pushgateway: `:9091`)* |
| **Observability UI** | Grafana 11.5.2 + Postgres | Pre-provisioned drift dashboard & visual alert rules | [`http://localhost:3000`](http://localhost:3000) *(`admin` / `admin`)* |

---

## Repository Layout

```text
spark-mlflow-starter/
├── .github/workflows/ci.yml      # Ruff, uv lock, pytest, Gitleaks, Semgrep, Trivy CI
├── docker-compose.yml            # Full local MLOps stack (pinned container tags)
├── Makefile                      # GNU make targets (up, seed-data, train, infer, monitor, test)
├── pyproject.toml                # Python 3.11+ dependencies (PySpark, Feast, MLflow, Evidently, LightGBM)
├── uv.lock                       # Reproducible dependency lockfile
├── docker/
│   ├── mlflow/Dockerfile         # MLflow server image with psycopg2 + boto3
│   └── spark-jupyter/Dockerfile  # PySpark + JupyterLab + LightGBM + Hadoop-AWS JARs
├── infra/
│   ├── minio/init-buckets.sh     # Creates `feast-offline` and `mlflow` buckets
│   ├── postgres/init-databases.sql # Creates `mlops_monitoring.drift_runs` table
│   ├── prometheus/prometheus.yml # Scrapes Pushgateway (`honor_labels: true`)
│   └── grafana/                  # Provisioned datasources, alert rules, and dashboard
├── feature_repo/
│   ├── feature_store.yaml        # MinIO S3 offline + Redis online configuration
│   └── features.py               # Milestone 1: Entity, FileSource, FeatureView
├── scripts/
│   ├── download_data.py          # Manifest-driven Cloudflare R2 & SHA-256 dataset downloader
│   ├── download_data.sh          # macOS / Linux / Git Bash downloader wrapper
│   ├── download_data.ps1         # Windows PowerShell downloader wrapper
│   ├── seed_data.py              # Builds T0/T1/T2 Parquets (R2 landing-first or --synthetic)
│   └── run.ps1                   # Windows PowerShell equivalent of Makefile targets
├── src/
│   ├── common/                   # Settings, SparkSession, shared feature windows, Feast & modeling helpers
│   ├── 01_build_features.py      # Milestone 1: PySpark Window features + Feast sync
│   ├── 02_train_model.py         # Milestone 2: Feast join, temporal split, MLflow @champion gate
│   ├── 03_batch_inference.py     # Milestone 3: Decoupled inference via models:/...@champion
│   └── 04_drift_monitoring.py    # Milestone 4: Evidently AI -> Pushgateway & Postgres
├── notebooks/
│   └── sandbox.ipynb             # Milestone 2: Logistic Regression vs LightGBM comparison
├── tests/
│   ├── test_download_data.py     # Verifies R2 manifest download, SHA-256 & endpoint overrides
│   ├── test_seed_data.py         # Verifies T0/T1/T2 schemas, split boundaries, and drift injection
│   ├── test_infra_config.py      # Verifies Feast, Prometheus, Grafana provisioning
│   ├── test_build_features.py    # Milestone 1: leak-free rolling windows & Feast definitions
│   ├── test_modeling.py          # Milestone 2: temporal split, business profit, champion gate
│   ├── test_batch_inference.py   # Milestone 3: signature-driven decoupled scoring
│   └── test_drift_monitoring.py  # Milestone 4: Evidently parsing, drift rule, Prometheus metrics
└── docs/
    ├── STUDENT_ASSIGNMENT.md     # Problem statement, 10-dataset R2 landing table & data dictionary
    ├── SANITY_CHECKS.md          # Checkpoints & expected numbers for Setup and Milestones 1–4
    ├── architecture.md           # Design, model comparison, drift diagnosis & Grafana screenshots
    ├── runbook.md                # Operations & troubleshooting
    └── images/                   # Grafana & MLflow evidence screenshots
```

---

## Quickstart

### 1. Configure Environment & Start the Local MLOps Stack
```bash
cp .env.example .env
# Fill in R2_ACCOUNT_ID, R2_BUCKET_NAME, R2_PREFIX=course-2026,
# R2_STUDENT_ACCESS_KEY_ID, and R2_STUDENT_SECRET_ACCESS_KEY in .env
# (the same Cloudflare R2 credentials used in spark-lakehouse-starter).
make up          # Windows PowerShell: .\scripts\run.ps1 -Task up
make ps          # Windows PowerShell: .\scripts\run.ps1 -Task ps
```

### 2. Download & Seed the Time-Split Datasets (`T0`, `T1`, `T2`)
- **Primary — Cloudflare R2 dataset (exact same data as `spark-lakehouse-starter`):**
  ```bash
  ./scripts/download_data.sh      # Windows PowerShell: .\scripts\download_data.ps1
  # Or via running stack container: make download-data
  make seed-data                  # PowerShell: .\scripts\run.ps1 -Task seed-data
  ```
  *(If `./data/landing` is empty and `R2_*` or `DATASET_DOWNLOAD_URL` is configured in `.env`, `make seed-data` automatically runs the SHA-256-verified R2 download before generating the splits. Use `./scripts/download_data.sh --verify-only` to re-check local checksums without re-downloading.)*
- **Reuse an existing local landing directory:**
  ```bash
  docker compose exec -T spark-jupyter python scripts/seed_data.py \
    --from-landing /path/to/mounted/landing
  ```
- **Offline synthetic fallback (no R2 credentials required):**
  ```bash
  make seed-data-synthetic        # PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
  ```

This writes three Parquet files into `./data/`:
- `data/raw_T0_train.parquet` — Months 1–6 (`2026-01-01` – `2026-06-30`), includes `churned_within_30d`.
- `data/raw_T1_prod_normal.parquet` — Month 7 (`2026-07-01` – `2026-07-31`, or `2026-07-01` – `2026-07-19` on the 200-day student R2 slice), unlabeled normal production batch.
- `data/raw_T2_prod_drift.parquet` — Month 8 (`2026-08-01` – `2026-08-31`, derived from `T1` shifted `+31d` when August partitions are absent), unlabeled production batch exhibiting +40% `daily_hours` shift and 15% `NULL` `enps_score`.

### 3. Complete Milestones 1–4
1. **Milestone 1 (`feature_repo/features.py` + `src/01_build_features.py`):** Compute rolling 7d/30d PySpark features, apply Feast definitions, materialize to MinIO & Redis, and verify point-in-time joins.
2. **Milestone 2 (`notebooks/sandbox.ipynb` + `src/02_train_model.py`):** Compare Logistic Regression vs. LightGBM on a strict temporal split, log metrics/plots/signature to MLflow, and promote `@champion`.
3. **Milestone 3 (`src/03_batch_inference.py`):** Load `models:/corptech_employee_churn@champion` and score `T1` and `T2`.
4. **Milestone 4 (`src/04_drift_monitoring.py`):** Run Evidently AI against `T0` vs `T1` and `T0` vs `T2`, export HTML reports, push metrics to Prometheus Pushgateway + Postgres, and inspect the Grafana dashboard & alerts (`http://localhost:3000`).

### 4. Run Starter Tests & Lint
```bash
make test        # PowerShell: .\scripts\run.ps1 -Task test
make lint        # PowerShell: .\scripts\run.ps1 -Task lint
```

---

## CI & Security Checks

GitHub Actions ([`.github/workflows/ci.yml`](./.github/workflows/ci.yml)) runs 5 checks on pushes and pull requests to `main` and `develop`:
- `lint-and-uv`: `uv lock --check`, `uv sync --frozen --dev`, `ruff check .`, `ruff format --check .`, `bash -n infra/minio/init-buckets.sh`, `bash -n scripts/download_data.sh`, `docker compose config --quiet`
- `unit-tests`: `uv run pytest -v` on Python 3.11 + Java 17
- `gitleaks`: Git history secret scan
- `semgrep`: OSS SAST across Python, Dockerfiles, Compose, and secrets
- `trivy`: `CRITICAL,HIGH` vulnerability, secret, and Dockerfile/Compose IaC scans
