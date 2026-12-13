"""Milestone 4: Evidently drift detection -> Prometheus Pushgateway & Postgres/Grafana.

Pipeline:
1. Load the reference dataset (`--reference`, `data/raw_T0_train.parquet`) and the scored
   production batch (`--current`, output of `src/03_batch_inference.py`).
2. Reference predictions: raw T0 has no `prediction_proba`, so it is scored once with the
   *same* registry model that scored the current batch (cached per model version). Rows
   the model was trained on (before the champion's `cutoff_date`) are masked to NaN:
   in-sample scores are over-confident and would make every healthy batch look drifted.
   Evidently ignores NaN, so prediction PSI is measured against out-of-sample predictions.
3. Evidently 0.7 report (`DataDriftPreset(method="psi")` on the 16 raw input columns,
   `ValueDrift(prediction_proba, psi)`, `MissingValueCount(enps_score)`) -> HTML report.
4. Drift decision (`mlops_dataset_drift_detected = 1`) when any of:
   - share of drifted columns `>= 0.3`,
   - prediction PSI `>= 0.2`,
   - any feature not listed in `EXPECTED_DRIFT_FEATURES` has PSI `>= 0.25` (significant
     shift). `tenure_years` / `months_since_promotion` grow with the calendar by design,
     so their drift is reported but does not page anyone.
5. Push gauges to the Pushgateway (`job=corptech_churn_drift`, `grouping_key={"batch": ...}`)
   and insert one audit row into Postgres `mlops_monitoring.drift_runs`.
"""

from __future__ import annotations

import argparse
import importlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

PREDICTION_COLUMN = "prediction_proba"
TIMESTAMP_FIELD = "event_timestamp"

# The 16 raw input columns shipped by the upstream daily snapshot (T0 minus keys & target).
CATEGORICAL_COLUMNS: list[str] = ["department", "seniority_level", "work_mode"]
NUMERIC_COLUMNS: list[str] = [
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]
MONITORED_COLUMNS: list[str] = [*CATEGORICAL_COLUMNS, *NUMERIC_COLUMNS]

# Features whose distribution shifts deterministically with the calendar date.
EXPECTED_DRIFT_FEATURES: frozenset[str] = frozenset({"tenure_years", "months_since_promotion"})

COLUMN_PSI_THRESHOLD = 0.1  # Evidently per-column drift threshold for PSI
DRIFT_SHARE_THRESHOLD = 0.3
PREDICTION_PSI_THRESHOLD = 0.2
SIGNIFICANT_FEATURE_PSI = 0.25


@dataclass
class DriftSummary:
    """Everything that is published to Prometheus and Postgres for one batch."""

    batch_name: str
    model_name: str
    model_version: str | None
    dataset_drift_detected: bool
    drifted_features_count: int
    drifted_features_share: float
    max_feature_psi: float
    prediction_drift_score: float
    enps_missing_ratio: float
    daily_hours_mean: float
    mean_predicted_prob: float
    report_path: str | None
    drift_reasons: list[str] = field(default_factory=list)
    feature_psi: dict[str, float] = field(default_factory=dict)
    missing_ratio: dict[str, float] = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Reference preparation
# --------------------------------------------------------------------------------------
def _champion_training_cutoff(model_uri: str) -> pd.Timestamp | None:
    """`cutoff_date` param of the run that produced the registry model (None if unknown)."""
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    client = MlflowClient()
    reference = model_uri.removeprefix("models:/")
    try:
        if "@" in reference:
            name, alias = reference.split("@", 1)
            version = client.get_model_version_by_alias(name, alias)
        else:
            name, _, number = reference.partition("/")
            version = client.get_model_version(name, number)
        run_id = version.run_id or version.tags.get("source_run_id")
        cutoff = client.get_run(run_id).data.params.get("cutoff_date") if run_id else None
    except MlflowException:
        return None
    return pd.Timestamp(cutoff, tz="UTC") if cutoff else None


def load_reference(reference_path: Path, current: pd.DataFrame, cache_dir: Path) -> pd.DataFrame:
    """Reference frame with out-of-sample `prediction_proba` (scored + cached if missing)."""
    reference = pd.read_parquet(reference_path)
    if PREDICTION_COLUMN in reference.columns or "model_uri" not in current.columns:
        return reference

    model_uri = str(current["model_uri"].iloc[0])
    version = str(current["model_version"].iloc[0])
    cache_path = cache_dir / f"reference_scored_{reference_path.stem}_v{version}.parquet"
    if cache_path.exists():
        print(f"Using cached scored reference {cache_path}")
        return pd.read_parquet(cache_path)

    print(f"Scoring reference {reference_path} with {model_uri} (v{version}) ...")
    inference = importlib.import_module("src.03_batch_inference")
    scored = inference.score(inference.enrich_with_rolling_features(reference_path), model_uri)

    cutoff = _champion_training_cutoff(model_uri)
    if cutoff is not None:
        in_sample = pd.to_datetime(scored[TIMESTAMP_FIELD], utc=True) < cutoff
        scored.loc[in_sample, PREDICTION_COLUMN] = np.nan
        print(
            f"Masked {int(in_sample.sum()):,} in-sample reference predictions "
            f"(< {cutoff.date()}); {int((~in_sample).sum()):,} out-of-sample rows remain"
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(cache_path, index=False)
    return scored


# --------------------------------------------------------------------------------------
# Evidently
# --------------------------------------------------------------------------------------
def run_evidently(
    reference: pd.DataFrame, current: pd.DataFrame, html_report_path: Path | None
) -> dict:
    """Run the Evidently 0.7 report and return `snapshot.dict()`."""
    from evidently import Report
    from evidently.metrics import MissingValueCount, ValueDrift
    from evidently.presets import DataDriftPreset

    metrics = [
        DataDriftPreset(
            columns=MONITORED_COLUMNS,
            method="psi",
            threshold=COLUMN_PSI_THRESHOLD,
            drift_share=DRIFT_SHARE_THRESHOLD,
        ),
        MissingValueCount(column="enps_score"),
    ]
    columns = list(MONITORED_COLUMNS)
    if PREDICTION_COLUMN in reference.columns and PREDICTION_COLUMN in current.columns:
        metrics.insert(1, ValueDrift(column=PREDICTION_COLUMN, method="psi"))
        columns.append(PREDICTION_COLUMN)

    report = Report(metrics, include_tests=True)
    snapshot = report.run(reference_data=reference[columns], current_data=current[columns])
    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_report_path))
    return snapshot.dict()


def parse_evidently(result: dict) -> dict:
    """Extract drift share, per-column PSI and missing-value counts from `snapshot.dict()`."""
    parsed: dict = {"drifted_count": 0.0, "drifted_share": 0.0, "psi": {}, "missing": {}}
    for metric in result.get("metrics", []):
        config = metric.get("config", {})
        kind = str(config.get("type", "")).rsplit(":", 1)[-1]
        value = metric.get("value")
        if kind == "DriftedColumnsCount":
            parsed["drifted_count"] = float(value["count"])
            parsed["drifted_share"] = float(value["share"])
        elif kind == "ValueDrift":
            parsed["psi"][config["column"]] = float(value)
        elif kind == "MissingValueCount":
            parsed["missing"][config["column"]] = float(value["share"])
    return parsed


def decide_drift(
    feature_psi: dict[str, float], drifted_share: float, prediction_psi: float
) -> list[str]:
    """Reasons why the batch counts as drifted (empty list = stable)."""
    reasons = []
    if drifted_share >= DRIFT_SHARE_THRESHOLD:
        reasons.append(f"drifted share {drifted_share:.3f} >= {DRIFT_SHARE_THRESHOLD}")
    if prediction_psi >= PREDICTION_PSI_THRESHOLD:
        reasons.append(f"prediction PSI {prediction_psi:.3f} >= {PREDICTION_PSI_THRESHOLD}")
    for feature, psi in sorted(feature_psi.items(), key=lambda kv: -kv[1]):
        if feature not in EXPECTED_DRIFT_FEATURES and psi >= SIGNIFICANT_FEATURE_PSI:
            reasons.append(f"{feature} PSI {psi:.3f} >= {SIGNIFICANT_FEATURE_PSI}")
    return reasons


def summarize(
    result: dict,
    current: pd.DataFrame,
    batch_name: str,
    model_name: str,
    report_path: Path | None,
) -> DriftSummary:
    """Combine Evidently output and simple batch statistics into one `DriftSummary`."""
    parsed = parse_evidently(result)
    feature_psi = {k: v for k, v in parsed["psi"].items() if k in MONITORED_COLUMNS}
    prediction_psi = float(parsed["psi"].get(PREDICTION_COLUMN, 0.0))
    reasons = decide_drift(feature_psi, parsed["drifted_share"], prediction_psi)

    missing_ratio = {c: float(current[c].isna().mean()) for c in MONITORED_COLUMNS}
    if "enps_score" in parsed["missing"]:
        missing_ratio["enps_score"] = parsed["missing"]["enps_score"]
    has_preds = PREDICTION_COLUMN in current.columns
    version = current["model_version"].iloc[0] if "model_version" in current.columns else None

    return DriftSummary(
        batch_name=batch_name,
        model_name=model_name,
        model_version=None if version is None or pd.isna(version) else str(version),
        dataset_drift_detected=bool(reasons),
        drifted_features_count=int(parsed["drifted_count"]),
        drifted_features_share=parsed["drifted_share"],
        max_feature_psi=max(feature_psi.values(), default=0.0),
        prediction_drift_score=prediction_psi,
        enps_missing_ratio=missing_ratio["enps_score"],
        daily_hours_mean=float(current["daily_hours"].mean()),
        mean_predicted_prob=float(current[PREDICTION_COLUMN].mean()) if has_preds else 0.0,
        report_path=str(report_path) if report_path is not None else None,
        drift_reasons=reasons,
        feature_psi=feature_psi,
        missing_ratio=missing_ratio,
    )


# --------------------------------------------------------------------------------------
# Sinks
# --------------------------------------------------------------------------------------
def build_registry(summary: DriftSummary):
    """Prometheus gauges (exact names from `src.common.config`) for one batch."""
    from prometheus_client import CollectorRegistry, Gauge

    registry = CollectorRegistry()
    Gauge(
        METRIC_DATASET_DRIFT_DETECTED, "1 if data or prediction drift detected", registry=registry
    ).set(float(summary.dataset_drift_detected))
    Gauge(METRIC_DATASET_DRIFT_SHARE, "Share of drifted monitored columns", registry=registry).set(
        summary.drifted_features_share
    )
    Gauge(METRIC_PREDICTION_DRIFT_SCORE, "PSI of prediction_proba", registry=registry).set(
        summary.prediction_drift_score
    )
    Gauge(METRIC_MEAN_PREDICTED_PROB, "Mean predicted churn probability", registry=registry).set(
        summary.mean_predicted_prob
    )
    psi = Gauge(METRIC_DATA_DRIFT_PSI, "Per-feature PSI", ["feature"], registry=registry)
    for feature, value in summary.feature_psi.items():
        psi.labels(feature=feature).set(value)
    missing = Gauge(
        METRIC_MISSING_VALUE_RATIO,
        "Per-feature missing-value share",
        ["feature"],
        registry=registry,
    )
    for feature, value in summary.missing_ratio.items():
        missing.labels(feature=feature).set(value)
    return registry


def push_metrics(summary: DriftSummary, pushgateway_url: str) -> None:
    """Replace this batch's metric group on the Pushgateway."""
    from prometheus_client import push_to_gateway

    push_to_gateway(
        pushgateway_url,
        job=PUSHGATEWAY_JOB_NAME,
        registry=build_registry(summary),
        grouping_key={"batch": summary.batch_name},
    )


INSERT_SQL = """
INSERT INTO drift_runs (
    batch_name, model_name, model_version, dataset_drift_detected, drifted_features_share,
    max_feature_psi, prediction_drift_score, enps_missing_ratio, daily_hours_mean,
    mean_predicted_prob, report_path
) VALUES (
    %(batch_name)s, %(model_name)s, %(model_version)s, %(dataset_drift_detected)s,
    %(drifted_features_share)s, %(max_feature_psi)s, %(prediction_drift_score)s,
    %(enps_missing_ratio)s, %(daily_hours_mean)s, %(mean_predicted_prob)s, %(report_path)s
) RETURNING id
"""


def write_postgres(summary: DriftSummary, dsn: str) -> int:
    """Insert one audit row into `mlops_monitoring.drift_runs`; returns its id."""
    import psycopg2

    with psycopg2.connect(dsn) as conn, conn.cursor() as cur:
        cur.execute(INSERT_SQL, asdict(summary))
        return int(cur.fetchone()[0])


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------
def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
    push: bool = True,
) -> DriftSummary:
    """Compute data/prediction drift with Evidently and publish to Prometheus + Postgres."""
    for path in (reference_path, current_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found - run `make seed-data` / `make infer`.")
    settings = Settings.from_env()

    import mlflow

    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    current = pd.read_parquet(current_path)
    reference = load_reference(reference_path, current, settings.data_dir)

    result = run_evidently(reference, current, html_report_path)
    summary = summarize(result, current, batch_name, settings.mlflow_model_name, html_report_path)

    status = "DRIFT" if summary.dataset_drift_detected else "STABLE"
    print(f"[{batch_name}] status={status} reasons={summary.drift_reasons or '-'}")
    print(
        f"[{batch_name}] drifted={summary.drifted_features_count}/{len(MONITORED_COLUMNS)} "
        f"(share {summary.drifted_features_share:.3f}), "
        f"daily_hours PSI={summary.feature_psi.get('daily_hours', float('nan')):.4f}, "
        f"prediction PSI={summary.prediction_drift_score:.4f}, "
        f"enps missing={summary.enps_missing_ratio:.3f}, "
        f"mean proba={summary.mean_predicted_prob:.4f}"
    )

    if push:
        push_metrics(summary, settings.pushgateway_url)
        row_id = write_postgres(summary, settings.monitoring_postgres_dsn)
        print(f"[{batch_name}] pushed to {settings.pushgateway_url}; drift_runs.id={row_id}")
    if html_report_path is not None:
        print(f"[{batch_name}] HTML report: {html_report_path}")
    print(json.dumps({k: v for k, v in asdict(summary).items() if k != "missing_ratio"}, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference dataset Parquet (e.g. data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
    )
    parser.add_argument(
        "--no-push",
        action="store_true",
        help="Only compute the report; skip Pushgateway and Postgres.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
        push=not args.no_push,
    )
