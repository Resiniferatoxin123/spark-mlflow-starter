"""Tests for Milestone 1: leak-free PySpark rolling features and Feast definitions."""

from __future__ import annotations

import importlib
import os
import sys
from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from feature_repo import features as feast_defs

build_features = importlib.import_module("src.01_build_features")


@pytest.fixture(scope="module")
def spark():
    from src.common.spark_session import get_spark_session

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    session = get_spark_session("test-build-features", master="local[1]", shuffle_partitions=1)
    yield session
    session.stop()


def _raw_snapshot(days: int = 40, hours_after: dict[int, float] | None = None) -> pd.DataFrame:
    """Two employees with one row per day; EMP_A works 10h on days divisible by 3."""
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = []
    for emp_id in ("EMP_A", "EMP_B"):
        for day in range(days):
            hours = 10.0 if (emp_id == "EMP_A" and day % 3 == 0) else 8.0
            if hours_after and emp_id == "EMP_A" and day in hours_after:
                hours = hours_after[day]
            rows.append(
                {
                    "emp_id": emp_id,
                    "event_timestamp": start + timedelta(days=day),
                    "department": "Data",
                    "seniority_level": "Mid",
                    "work_mode": "Hybrid",
                    "hourly_rate_eur": 50.0,
                    "compa_ratio": 1.0,
                    "tenure_years": 2.0,
                    "months_since_promotion": 10.0,
                    "distance_km": 5.0,
                    "daily_hours": hours,
                    "is_weekend_work": 1 if day % 7 == 0 else 0,
                    "billable_ratio": 0.5 if day % 2 else 1.0,
                    "enps_score": 7.0,
                    "work_life_balance": 3.0,
                    "compensation_fairness": 3.0,
                    "manager_support": 4.0,
                    "career_growth": 3.0,
                }
            )
    return pd.DataFrame(rows)


def _compute(spark, raw: pd.DataFrame) -> pd.DataFrame:
    sdf = spark.createDataFrame(raw)
    return build_features.to_feast_pandas(build_features.compute_rolling_features(sdf))


def test_rolling_features_match_pandas_reference(spark) -> None:
    raw = _raw_snapshot()
    result = _compute(spark, raw)

    assert list(result.columns) == build_features.OUTPUT_COLUMNS
    assert len(result) == len(raw)
    assert str(result["event_timestamp"].dt.tz) == "UTC"
    assert str(result["created_timestamp"].dt.tz) == "UTC"

    expected = raw.sort_values(["emp_id", "event_timestamp"]).reset_index(drop=True)
    grouped = expected.groupby("emp_id")
    expected["avg_daily_hours_7d"] = grouped["daily_hours"].transform(
        lambda s: s.rolling(7, min_periods=1).mean()
    )
    expected["avg_daily_hours_30d"] = grouped["daily_hours"].transform(
        lambda s: s.rolling(30, min_periods=1).mean()
    )
    expected["overtime_days_7d"] = grouped["daily_hours"].transform(
        lambda s: (s > 9.0).astype(int).rolling(7, min_periods=1).sum()
    )
    expected["weekend_work_days_30d"] = grouped["is_weekend_work"].transform(
        lambda s: s.rolling(30, min_periods=1).sum()
    )
    expected["avg_billable_ratio_30d"] = grouped["billable_ratio"].transform(
        lambda s: s.rolling(30, min_periods=1).mean()
    )

    for column in feast_defs.ROLLING_FEATURES:
        pd.testing.assert_series_equal(
            result[column].astype("float64"),
            expected[column].astype("float64"),
            check_names=False,
        )
    assert result["overtime_days_7d"].dtype == "int64"
    assert result["weekend_work_days_30d"].dtype == "int64"


def test_rolling_features_do_not_leak_future_values(spark) -> None:
    """Changing day 20 must not change any feature value on days 0..19."""
    baseline = _compute(spark, _raw_snapshot())
    changed = _compute(spark, _raw_snapshot(hours_after={20: 24.0}))

    cutoff = datetime(2026, 1, 21, tzinfo=timezone.utc)
    past = (baseline["emp_id"] == "EMP_A") & (baseline["event_timestamp"] < cutoff)
    future = (baseline["emp_id"] == "EMP_A") & (baseline["event_timestamp"] >= cutoff)
    for column in feast_defs.ROLLING_FEATURES:
        pd.testing.assert_series_equal(
            baseline.loc[past, column], changed.loc[past, column], check_names=False
        )
    assert (
        changed.loc[future, "avg_daily_hours_7d"] > baseline.loc[future, "avg_daily_hours_7d"]
    ).any()


def test_write_offline_features_to_local_path(tmp_path, spark) -> None:
    from src.common.config import Settings

    result = _compute(spark, _raw_snapshot(days=5))
    target = tmp_path / "features" / "employee_churn_features.parquet"
    build_features.write_offline_features(result, str(target), Settings.from_env())

    reloaded = pd.read_parquet(target)
    assert len(reloaded) == len(result)
    assert str(reloaded["event_timestamp"].dt.tz) == "UTC"


def test_feast_definitions_are_consistent() -> None:
    fv = feast_defs.employee_churn_features
    assert feast_defs.employee.join_key == "emp_id"
    assert fv.name == "employee_churn_features"
    assert fv.online is True
    assert fv.batch_source.path == feast_defs.OFFLINE_FEATURES_URI
    assert fv.batch_source.timestamp_field == "event_timestamp"
    assert fv.batch_source.created_timestamp_column == "created_timestamp"
    assert {f.name for f in fv.features} == set(feast_defs.ALL_FEATURES)
    assert len(feast_defs.feature_refs()) == len(feast_defs.ALL_FEATURES)
