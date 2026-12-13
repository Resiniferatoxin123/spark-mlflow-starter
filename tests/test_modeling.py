"""Tests for Milestone 2 helpers: temporal split, business profit, threshold and champion gate."""

from __future__ import annotations

import importlib

import numpy as np
import pandas as pd
import pytest

from src.common import modeling

train_model = importlib.import_module("src.02_train_model")


def _frame(days: int = 90, employees: int = 30, seed: int = 0) -> pd.DataFrame:
    """Synthetic daily employee frame with a learnable churn signal in `compa_ratio`."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01", tz="UTC")
    rows = []
    for e in range(employees):
        compa = rng.uniform(0.7, 1.3)
        for d in range(days):
            risk = 1 / (1 + np.exp(12 * (compa - 0.85)))
            rows.append(
                {
                    "emp_id": f"EMP_{e:04d}",
                    "event_timestamp": start + pd.Timedelta(days=d),
                    "compa_ratio": compa,
                    "daily_hours": rng.uniform(0, 10),
                    "enps_score": np.nan if rng.random() < 0.1 else rng.integers(0, 11),
                    "department": rng.choice(["Data", "Sales"]),
                    modeling.TARGET: int(rng.random() < risk * 0.5),
                }
            )
    return pd.DataFrame(rows)


def test_business_profit_formula() -> None:
    y_true = [1, 1, 0, 0, 1]
    y_pred = [1, 0, 1, 0, 1]  # TP=2, FP=1
    assert modeling.business_profit(y_true, y_pred) == 2 * 13_000 - 1 * 2_000


def test_best_threshold_maximises_profit() -> None:
    y_true = np.array([1, 1, 0, 0, 0, 0])
    proba = np.array([0.9, 0.6, 0.55, 0.2, 0.1, 0.05])
    threshold, profit = modeling.best_threshold(y_true, proba)
    assert profit == 26_000  # both churners flagged, the 0.55 negative excluded
    assert 0.55 < threshold <= 0.6


def test_temporal_split_is_strictly_chronological() -> None:
    frame = _frame(days=40, employees=3)
    train, valid = modeling.temporal_split(frame, "2026-01-21")
    cutoff = pd.Timestamp("2026-01-21", tz="UTC")
    assert train["event_timestamp"].max() < cutoff <= valid["event_timestamp"].min()
    assert len(train) + len(valid) == len(frame)
    with pytest.raises(ValueError):
        modeling.temporal_split(frame, "2030-01-01")


def test_split_summary_counts() -> None:
    df = pd.DataFrame({"emp_id": ["A", "A", "B", "C"], modeling.TARGET: [1, 1, 0, 1]})
    summary = modeling.split_summary(df)
    assert summary["positives"] == 3
    assert summary["churned_employees"] == 2
    assert summary["positive_rate"] == pytest.approx(0.75)


@pytest.mark.parametrize("family", modeling.MODEL_FAMILIES)
def test_fit_candidate_handles_nulls_and_logs_metrics(family: str) -> None:
    frame = _frame()
    train, valid = modeling.temporal_split(frame, "2026-03-01")
    params = modeling.default_params(family)
    if family == "lightgbm":
        params |= {"n_estimators": 30, "min_child_samples": 5}
    candidate = modeling.fit_candidate(
        family, train, valid, ["compa_ratio", "daily_hours", "enps_score"], ["department"], params
    )
    assert 0.0 < candidate.threshold < 1.0
    assert set(candidate.metrics) >= {"roc_auc", "f1", "business_profit_eur"}
    assert candidate.metrics["roc_auc"] > 0.7  # the synthetic signal is learnable
    assert len(candidate.valid_proba) == len(valid)

    importance = modeling.feature_importance(candidate.pipeline)
    assert "compa_ratio" in importance.index
    assert importance.index[0] == "compa_ratio"


def test_plot_feature_importance_writes_png(tmp_path) -> None:
    path = modeling.plot_feature_importance(
        pd.Series({"a": 3.0, "b": 1.0}), "test", tmp_path / "plots" / "fi.png"
    )
    assert path.exists() and path.read_bytes()[:4] == b"\x89PNG"


def test_champion_gate_rule() -> None:
    challenger = {"business_profit_eur": 100.0, "roc_auc": 0.80}
    assert modeling.is_better(challenger, None)  # no champion yet -> promote
    assert modeling.is_better(challenger, {"business_profit_eur": 50.0, "roc_auc": 0.99})
    assert not modeling.is_better(challenger, {"business_profit_eur": 150.0, "roc_auc": 0.5})
    assert not modeling.is_better(challenger, dict(challenger))  # equal -> keep champion
    assert modeling.is_better(challenger, {"business_profit_eur": 100.0, "roc_auc": 0.79})


def test_prepare_features_uses_model_feature_order_and_float_dtypes() -> None:
    row = {name: 1 for name in train_model.NUMERIC_FEATURES}
    row |= {"department": "Data", "seniority_level": "Mid", "work_mode": "Remote", "extra": 1}
    X = train_model._prepare_features(pd.DataFrame([row]))
    assert list(X.columns) == train_model.MODEL_FEATURES
    assert all(X[c].dtype == "float64" for c in train_model.NUMERIC_FEATURES)
    assert X["department"].iloc[0] == "Data"
