"""Milestone 1: PySpark feature engineering & Feast offline/online materialization.

Pipeline:
1. Read the labeled daily snapshot (`data/raw_T0_train.parquet`) with PySpark.
2. Compute leak-free rolling 7d / 30d behavioural features per `emp_id` with `Window`
   functions that only look at the current and earlier rows (`rowsBetween(-6, 0)`,
   `rowsBetween(-29, 0)`), so no value ever depends on a future day.
3. Write the feature table as a single Parquet file to MinIO
   (`s3://feast-offline/features/employee_churn_features.parquet`) with UTC timestamps.
4. `apply` the Feast definitions, materialize the latest values into Redis and verify
   point-in-time-correct historical retrieval plus online lookups.
"""

from __future__ import annotations

import argparse
import tempfile
import time
from datetime import timedelta
from pathlib import Path

import pandas as pd
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from feature_repo.features import (
    ALL_FEATURES,
    CREATED_TIMESTAMP_FIELD,
    ENTITY_KEY,
    FEATURE_VIEW_NAME,
    OFFLINE_FEATURES_URI,
    ROLLING_FEATURES,
    TIMESTAMP_FIELD,
    feature_refs,
)
from src.common.config import Settings
from src.common.feast_utils import get_historical_features_chunked
from src.common.spark_session import get_spark_session

OVERTIME_HOURS_THRESHOLD = 9.0
WINDOW_7D_ROWS = 7
WINDOW_30D_ROWS = 30

OUTPUT_COLUMNS: list[str] = [ENTITY_KEY, TIMESTAMP_FIELD, *ALL_FEATURES, CREATED_TIMESTAMP_FIELD]


def compute_rolling_features(df: DataFrame) -> DataFrame:
    """Add leak-free rolling behavioural features to a daily employee snapshot.

    Each employee has one row per calendar day. The windows are ordered by
    `event_timestamp` and bounded by the current row, so day `t` only sees days `<= t`.
    The first days of an employee use a shorter (partial) window.
    """
    by_employee = Window.partitionBy(ENTITY_KEY).orderBy(TIMESTAMP_FIELD)
    last_7 = by_employee.rowsBetween(-(WINDOW_7D_ROWS - 1), Window.currentRow)
    last_30 = by_employee.rowsBetween(-(WINDOW_30D_ROWS - 1), Window.currentRow)

    is_overtime = F.when(F.col("daily_hours") > OVERTIME_HOURS_THRESHOLD, 1).otherwise(0)

    return (
        df.withColumn("avg_daily_hours_7d", F.avg("daily_hours").over(last_7))
        .withColumn("avg_daily_hours_30d", F.avg("daily_hours").over(last_30))
        .withColumn("overtime_days_7d", F.sum(is_overtime).over(last_7).cast("long"))
        .withColumn("weekend_work_days_30d", F.sum("is_weekend_work").over(last_30).cast("long"))
        .withColumn("avg_billable_ratio_30d", F.avg("billable_ratio").over(last_30))
        .withColumn(CREATED_TIMESTAMP_FIELD, F.current_timestamp())
        .select(*OUTPUT_COLUMNS)
    )


def to_feast_pandas(df: DataFrame) -> pd.DataFrame:
    """Collect the Spark feature table to pandas with tz-aware UTC timestamps.

    Spark writes a temporary local Parquet (TIMESTAMP_MICROS, UTC-adjusted) that pandas reads
    back. This avoids the JVM Arrow bridge, which is sensitive to the Java version.
    """
    with tempfile.TemporaryDirectory(prefix="churn_features_") as tmp_dir:
        local_path = str(Path(tmp_dir) / "features.parquet")
        df.orderBy(ENTITY_KEY, TIMESTAMP_FIELD).write.mode("overwrite").parquet(local_path)
        pdf = pd.read_parquet(local_path)

    pdf = pdf.sort_values([ENTITY_KEY, TIMESTAMP_FIELD], kind="stable").reset_index(drop=True)
    for column in (TIMESTAMP_FIELD, CREATED_TIMESTAMP_FIELD):
        series = pd.to_datetime(pdf[column])
        pdf[column] = (
            series.dt.tz_localize("UTC") if series.dt.tz is None else series.dt.tz_convert("UTC")
        )
    for column in ("overtime_days_7d", "weekend_work_days_30d"):
        pdf[column] = pdf[column].astype("int64")
    return pdf[OUTPUT_COLUMNS]


def write_offline_features(pdf: pd.DataFrame, output_uri: str, settings: Settings) -> None:
    """Write the feature table as one Parquet file (local path or MinIO `s3://` URI)."""
    storage_options = None
    if output_uri.startswith("s3://"):
        storage_options = {
            "key": settings.aws_access_key_id,
            "secret": settings.aws_secret_access_key,
            "client_kwargs": {"endpoint_url": settings.s3_endpoint_url},
        }
    else:
        Path(output_uri).parent.mkdir(parents=True, exist_ok=True)
    pdf.to_parquet(output_uri, index=False, storage_options=storage_options)


def verify_historical_features(store, features_pdf: pd.DataFrame, sample_size: int) -> None:
    """Show that `get_historical_features` is point-in-time correct (no future leakage).

    1. Querying at the exact feature timestamps returns the same-day values and keeps
       the entity row count.
    2. Querying one second *before* each timestamp must return the previous day's values
       (or NULL on an employee's first day) - never the value of the day being predicted.
    """
    sample = features_pdf.sample(n=min(sample_size, len(features_pdf)), random_state=42)
    entity_df = sample[[ENTITY_KEY, TIMESTAMP_FIELD]].reset_index(drop=True)
    refs = feature_refs()

    same_time = store.get_historical_features(entity_df=entity_df, features=refs).to_df()
    if len(same_time) != len(entity_df):
        raise RuntimeError(f"Row count changed: {len(entity_df)} -> {len(same_time)}")
    if same_time[ROLLING_FEATURES].isna().any().any():
        raise RuntimeError("Historical retrieval returned NULL rolling features.")
    merged = same_time.merge(
        sample, on=[ENTITY_KEY, TIMESTAMP_FIELD], suffixes=("", "_expected"), validate="1:1"
    )
    for column in ROLLING_FEATURES:
        pd.testing.assert_series_equal(
            merged[column].astype("float64"),
            merged[f"{column}_expected"].astype("float64"),
            check_names=False,
        )
    print(f"  [OK] {len(same_time):,} rows at exact timestamps match the offline table")

    previous_day = features_pdf[[ENTITY_KEY, TIMESTAMP_FIELD, "avg_daily_hours_7d"]].copy()
    previous_day["expected_prev"] = previous_day.groupby(ENTITY_KEY)["avg_daily_hours_7d"].shift(1)
    shifted_entities = entity_df.copy()
    shifted_entities["query_ts"] = shifted_entities[TIMESTAMP_FIELD] - timedelta(seconds=1)
    shifted = store.get_historical_features(
        entity_df=shifted_entities[[ENTITY_KEY, "query_ts"]].rename(
            columns={"query_ts": TIMESTAMP_FIELD}
        ),
        features=[f"{FEATURE_VIEW_NAME}:avg_daily_hours_7d"],
    ).to_df()
    shifted[TIMESTAMP_FIELD] = shifted[TIMESTAMP_FIELD] + timedelta(seconds=1)
    check = shifted.merge(previous_day, on=[ENTITY_KEY, TIMESTAMP_FIELD], suffixes=("", "_day"))
    pd.testing.assert_series_equal(
        check["avg_daily_hours_7d"].astype("float64"),
        check["expected_prev"].astype("float64"),
        check_names=False,
    )
    print(
        f"  [OK] {len(check):,} rows queried 1s before their timestamp return the previous "
        "day's values -> no future leakage"
    )


def verify_full_retrieval(store, features_pdf: pd.DataFrame) -> None:
    """Retrieve features for the full spine (chunked) and check row count & completeness."""
    spine = features_pdf[[ENTITY_KEY, TIMESTAMP_FIELD]]
    joined = get_historical_features_chunked(store, spine, feature_refs(), verbose=True)
    null_rolling = int(joined[ROLLING_FEATURES].isna().sum().sum())
    if null_rolling:
        raise RuntimeError(f"Full retrieval returned {null_rolling} NULL rolling feature values.")
    print(f"  [OK] full spine: {len(spine):,} rows in -> {len(joined):,} rows out, 0 NULL rolling")


def verify_online_features(store, features_pdf: pd.DataFrame, emp_id: str = "EMP_0001") -> None:
    """Read the latest feature values for one employee from Redis and compare to offline."""
    started = time.perf_counter()
    online = store.get_online_features(
        features=feature_refs(), entity_rows=[{ENTITY_KEY: emp_id}]
    ).to_dict()
    latency_ms = (time.perf_counter() - started) * 1000

    missing = [name for name in ROLLING_FEATURES if online[name][0] is None]
    if missing:
        raise RuntimeError(f"Online store returned NULL for {emp_id}: {missing}")

    latest = features_pdf[features_pdf[ENTITY_KEY] == emp_id].iloc[-1]
    for name in ROLLING_FEATURES:
        if abs(float(online[name][0]) - float(latest[name])) > 1e-9:
            raise RuntimeError(f"Online value mismatch for {name}: {online[name][0]}")
    print(f"  [OK] Redis returned {len(ALL_FEATURES)} features for {emp_id} in {latency_ms:.1f} ms")
    for name in ROLLING_FEATURES:
        print(f"       {name:<24} = {online[name][0]}")


def sync_feast(
    feast_repo: Path, features_pdf: pd.DataFrame, sample_size: int, verify_full: bool = False
) -> None:
    """Apply Feast definitions, materialize into Redis and run verification checks."""
    from feast import FeatureStore

    from feature_repo.features import employee, employee_churn_features, employee_features_source

    store = FeatureStore(repo_path=str(feast_repo))
    store.apply([employee, employee_features_source, employee_churn_features])
    print("Feast apply: entity 'emp_id', feature view 'employee_churn_features' registered")

    start = features_pdf[TIMESTAMP_FIELD].min().to_pydatetime()
    end = features_pdf[TIMESTAMP_FIELD].max().to_pydatetime() + timedelta(seconds=1)
    store.materialize(start_date=start, end_date=end)
    print(f"Materialized {start.date()} .. {end.date()} into Redis")

    print("Verifying point-in-time historical retrieval:")
    verify_historical_features(store, features_pdf, sample_size)
    if verify_full:
        verify_full_retrieval(store, features_pdf)
    print("Verifying online retrieval:")
    verify_online_features(store, features_pdf)


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
    sample_size: int = 2_000,
    verify_full: bool = False,
) -> None:
    """Compute PySpark rolling features and materialize them into Feast."""
    if not input_path.exists():
        raise FileNotFoundError(f"{input_path} not found - run `make seed-data` first.")

    settings = Settings.from_env()
    spark: SparkSession = get_spark_session(
        "build-features",
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    try:
        raw = spark.read.parquet(str(input_path))
        features = compute_rolling_features(raw)
        features_pdf = to_feast_pandas(features)
    finally:
        spark.stop()

    write_offline_features(features_pdf, output_uri, settings)
    print(
        f"Wrote {len(features_pdf):,} rows x {features_pdf.shape[1]} cols "
        f"({features_pdf[ENTITY_KEY].nunique():,} employees) to {output_uri}"
    )

    if skip_materialize:
        print("Skipping Feast apply/materialize (--skip-materialize).")
        return
    sync_feast(feast_repo, features_pdf, sample_size, verify_full)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=2_000,
        help="Entity rows used for the point-in-time verification (default: 2000).",
    )
    parser.add_argument(
        "--verify-full",
        action="store_true",
        help="Also retrieve historical features for the full input spine (slower, chunked).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
        sample_size=args.sample_size,
        verify_full=args.verify_full,
    )
