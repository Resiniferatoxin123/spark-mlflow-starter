"""Tests for Milestone 4: Evidently parsing, drift decision rule and Prometheus metrics."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
)

monitoring = importlib.import_module("src.04_drift_monitoring")


def _raw(n: int, seed: int, hours_factor: float = 1.0, enps_null: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "department": rng.choice(["Data", "Sales", "Finance"], n),
            "seniority_level": rng.choice(["Junior", "Mid", "Senior"], n),
            "work_mode": rng.choice(["Hybrid", "Remote"], n),
            "hourly_rate_eur": rng.normal(53, 15, n),
            "compa_ratio": rng.normal(1.0, 0.14, n),
            "tenure_years": rng.uniform(0, 8, n),
            "months_since_promotion": rng.uniform(0, 90, n),
            "distance_km": rng.uniform(1, 95, n),
            "daily_hours": rng.choice([0.0, 7.5, 8.0, 9.0], n) * hours_factor,
            "is_weekend_work": rng.integers(0, 2, n),
            "billable_ratio": rng.uniform(0, 1, n),
            "enps_score": rng.integers(0, 11, n).astype(float),
            "work_life_balance": rng.integers(1, 6, n).astype(float),
            "compensation_fairness": rng.integers(1, 6, n).astype(float),
            "manager_support": rng.integers(1, 6, n).astype(float),
            "career_growth": rng.integers(1, 6, n).astype(float),
            "prediction_proba": rng.beta(1, 20, n),
        }
    )
    df.loc[rng.random(n) < enps_null, "enps_score"] = np.nan
    df["model_version"] = "7"
    return df


def test_monitored_columns_are_the_16_raw_inputs() -> None:
    assert len(monitoring.MONITORED_COLUMNS) == 16
    assert "prediction_proba" not in monitoring.MONITORED_COLUMNS
    assert monitoring.EXPECTED_DRIFT_FEATURES <= set(monitoring.MONITORED_COLUMNS)


def test_parse_evidently_result_structure() -> None:
    result = {
        "metrics": [
            {
                "config": {"type": "evidently:metric_v2:DriftedColumnsCount"},
                "value": {"count": 3.0, "share": 0.1875},
            },
            {
                "config": {"type": "evidently:metric_v2:ValueDrift", "column": "daily_hours"},
                "value": 4.41,
            },
            {
                "config": {"type": "evidently:metric_v2:MissingValueCount", "column": "enps_score"},
                "value": {"count": 3117.0, "share": 0.15},
            },
        ]
    }
    parsed = monitoring.parse_evidently(result)
    assert parsed["drifted_count"] == 3 and parsed["drifted_share"] == pytest.approx(0.1875)
    assert parsed["psi"] == {"daily_hours": 4.41}
    assert parsed["missing"] == {"enps_score": 0.15}


@pytest.mark.parametrize(
    ("feature_psi", "share", "prediction_psi", "drift"),
    [
        # T1-like: only calendar-driven features drift -> stable
        (
            {"tenure_years": 0.23, "months_since_promotion": 0.71, "daily_hours": 0.004},
            0.125,
            0.07,
            False,
        ),
        # T2-like: severe daily_hours shift -> drift
        ({"months_since_promotion": 0.71, "daily_hours": 4.41}, 0.1875, 0.09, True),
        ({"daily_hours": 0.01}, 0.30, 0.0, True),  # many columns drift
        ({"daily_hours": 0.01}, 0.0, 0.25, True),  # predictions drift
    ],
)
def test_decide_drift(feature_psi, share, prediction_psi, drift) -> None:
    assert bool(monitoring.decide_drift(feature_psi, share, prediction_psi)) is drift


def test_evidently_report_flags_shift_and_missing_values(tmp_path) -> None:
    reference = _raw(3000, seed=0)
    stable = _raw(1000, seed=1)
    drifted = _raw(1000, seed=2, hours_factor=1.4, enps_null=0.15)

    html = tmp_path / "reports" / "drift_T2.html"
    stable_summary = monitoring.summarize(
        monitoring.run_evidently(reference, stable, None), stable, "T1_normal", "m", None
    )
    drift_summary = monitoring.summarize(
        monitoring.run_evidently(reference, drifted, html), drifted, "T2_drift", "m", html
    )

    assert html.exists() and html.stat().st_size > 10_000
    assert not stable_summary.dataset_drift_detected
    assert drift_summary.dataset_drift_detected
    assert drift_summary.feature_psi["daily_hours"] > 1.0
    assert drift_summary.enps_missing_ratio == pytest.approx(0.15, abs=0.03)
    assert stable_summary.enps_missing_ratio == 0.0
    assert drift_summary.model_version == "7"
    assert drift_summary.daily_hours_mean == pytest.approx(drifted["daily_hours"].mean())


def test_prometheus_registry_uses_grafana_metric_names() -> None:
    from prometheus_client import generate_latest

    summary = monitoring.DriftSummary(
        batch_name="T2_drift",
        model_name="m",
        model_version="1",
        dataset_drift_detected=True,
        drifted_features_count=3,
        drifted_features_share=0.1875,
        max_feature_psi=4.4,
        prediction_drift_score=0.09,
        enps_missing_ratio=0.15,
        daily_hours_mean=7.4,
        mean_predicted_prob=0.002,
        report_path=None,
        feature_psi={"daily_hours": 4.4},
        missing_ratio={"enps_score": 0.15},
    )
    text = generate_latest(monitoring.build_registry(summary)).decode()
    for name in (
        METRIC_DATASET_DRIFT_DETECTED,
        METRIC_DATASET_DRIFT_SHARE,
        METRIC_PREDICTION_DRIFT_SCORE,
        METRIC_MEAN_PREDICTED_PROB,
    ):
        assert f"{name} " in text
    assert f'{METRIC_DATA_DRIFT_PSI}{{feature="daily_hours"}} 4.4' in text
    assert f'{METRIC_MISSING_VALUE_RATIO}{{feature="enps_score"}} 0.15' in text
    assert f"{METRIC_DATASET_DRIFT_DETECTED} 1.0" in text


def test_insert_sql_matches_drift_runs_columns() -> None:
    from pathlib import Path

    ddl = (Path(__file__).resolve().parent.parent / "infra/postgres/init-databases.sql").read_text()
    for column in (
        "batch_name",
        "model_name",
        "model_version",
        "dataset_drift_detected",
        "drifted_features_share",
        "max_feature_psi",
        "prediction_drift_score",
        "enps_missing_ratio",
        "daily_hours_mean",
        "mean_predicted_prob",
        "report_path",
    ):
        assert column in ddl and f"%({column})s" in monitoring.INSERT_SQL
