"""Tests for Milestone 3: decoupled batch inference driven only by the MLflow model."""

from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.common import modeling

inference = importlib.import_module("src.03_batch_inference")
train_model = importlib.import_module("src.02_train_model")

REPO_ROOT = Path(__file__).resolve().parent.parent
NUMERIC = ["daily_hours", "enps_score", "overtime_days_7d"]
CATEGORICAL = ["department"]


def _batch(n: int = 60, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "emp_id": [f"EMP_{i % 6:04d}" for i in range(n)],
            "event_timestamp": pd.date_range("2026-07-01", periods=n, freq="h", tz="UTC"),
            "daily_hours": rng.uniform(0, 12, n),
            "enps_score": np.where(rng.random(n) < 0.2, np.nan, rng.integers(0, 11, n)),
            "overtime_days_7d": rng.integers(0, 5, n),
            "department": rng.choice(["Data", "Sales"], n),
        }
    )


@pytest.fixture(scope="module")
def saved_model_uri(tmp_path_factory) -> str:
    """A registry-like MLflow model saved exactly the way 02_train_model.py logs it."""
    import mlflow
    from mlflow.models import infer_signature

    train = _batch(400, seed=2)
    train["enps_score"] = train["enps_score"].fillna(5.0)
    y = (train["daily_hours"] > 8).astype(int)
    pipeline = modeling.build_pipeline("logreg", NUMERIC, CATEGORICAL)
    X = train[NUMERIC + CATEGORICAL].astype({c: "float64" for c in NUMERIC})
    pipeline.fit(X, y)

    path = tmp_path_factory.mktemp("model") / "churn_model"
    mlflow.sklearn.save_model(
        pipeline,
        str(path),
        signature=infer_signature(X, pipeline.predict_proba(X)),
        pyfunc_predict_fn="predict_proba",
        metadata={"decision_threshold": 0.3},
        skops_trusted_types=train_model._skops_trusted_types(pipeline),
    )
    return str(path)


def test_inference_module_is_decoupled_from_training_code() -> None:
    source = (REPO_ROOT / "src" / "03_batch_inference.py").read_text("utf-8")
    for forbidden in ("02_train_model", "common.modeling", "lightgbm", "sklearn", "joblib"):
        assert forbidden not in source, f"03_batch_inference.py must not reference {forbidden}"


def test_score_uses_signature_columns_and_metadata_threshold(saved_model_uri: str) -> None:
    batch = _batch()
    batch["unrelated_column"] = "ignored"
    scored = inference.score(batch, saved_model_uri)

    assert len(scored) == len(batch)
    assert scored["prediction_proba"].between(0, 1).all()
    assert not scored["prediction_proba"].isna().any()  # NULL enps_score is imputed
    assert set(scored["prediction"].unique()) <= {0, 1}
    assert (scored["prediction"] == (scored["prediction_proba"] >= 0.3)).all()
    assert scored["decision_threshold"].iloc[0] == pytest.approx(0.3)
    assert scored["model_version"].isna().all()  # local path -> no registry version
    assert "unrelated_column" in scored.columns  # monitored inputs are preserved


def test_model_input_rejects_missing_columns(saved_model_uri: str) -> None:
    import mlflow

    model = mlflow.pyfunc.load_model(saved_model_uri)
    with pytest.raises(ValueError, match="enps_score"):
        inference.model_input(_batch().drop(columns="enps_score"), model)


def test_resolve_model_version_for_non_registry_uri() -> None:
    assert inference.resolve_model_version("runs:/abc/model") is None


def test_enrich_with_rolling_features_reuses_training_windows(tmp_path) -> None:
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    days = 10
    raw = pd.DataFrame(
        {
            "emp_id": ["EMP_A"] * days,
            "event_timestamp": pd.date_range("2026-07-01", periods=days, freq="D", tz="UTC"),
            "daily_hours": [10.0, 8.0] * (days // 2),
            "is_weekend_work": [1, 0] * (days // 2),
            "billable_ratio": [1.0, 0.5] * (days // 2),
            "enps_score": [np.nan] + [7.0] * (days - 1),
        }
    )
    path = tmp_path / "batch.parquet"
    raw.to_parquet(path, index=False, coerce_timestamps="us")  # like seed_data.py

    enriched = inference.enrich_with_rolling_features(path)
    assert len(enriched) == days
    assert str(enriched["event_timestamp"].dt.tz) == "UTC"
    assert enriched["avg_daily_hours_7d"].iloc[-1] == pytest.approx(
        np.mean(raw["daily_hours"][-7:])
    )
    assert enriched["overtime_days_7d"].tolist()[:3] == [1, 1, 2]
    assert enriched["enps_score"].isna().sum() == 1  # raw inputs pass through untouched
