"""Reusable Milestone 2 helpers shared by `notebooks/sandbox.ipynb` and `src/02_train_model.py`.

Contents:
- loading the point-in-time-correct training frame from Feast,
- the strict chronological train/validation split,
- scikit-learn preprocessing + model pipelines (Logistic Regression, LightGBM),
- business-profit metric, decision-threshold tuning and evaluation,
- feature-importance plot.

The batch inference script (`src/03_batch_inference.py`) intentionally does **not** import
this module: it only talks to the MLflow Model Registry.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "churned_within_30d"
ENTITY_KEY = "emp_id"
TIMESTAMP_FIELD = "event_timestamp"

RETENTION_SAVINGS_EUR = 13_000.0  # EUR 15,000 replacement cost avoided - EUR 2,000 intervention
INTERVENTION_COST_EUR = 2_000.0

# Inner validation window used to tune the decision threshold *inside* the training period,
# so the reported validation metrics are not optimistically biased.
THRESHOLD_TUNING_DAYS = 30
THRESHOLD_GRID = np.round(np.arange(0.02, 0.981, 0.01), 2)

MODEL_FAMILIES = ("logreg", "lightgbm")


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def load_training_frame(
    entity_input: Path,
    feast_repo: Path,
    features: Sequence[str],
    cache_path: Path | None = None,
    verbose: bool = True,
) -> pd.DataFrame:
    """Return `(emp_id, event_timestamp, target, features...)` via Feast point-in-time join.

    The labeled entity spine comes from `entity_input` (T0); all feature values are pulled
    with `FeatureStore.get_historical_features` (chunked, see `src.common.feast_utils`).
    When `cache_path` exists it is reused (handy for the notebook); otherwise it is written.
    """
    if cache_path is not None and cache_path.exists():
        if verbose:
            print(f"Loading cached Feast training frame from {cache_path}")
        return pd.read_parquet(cache_path)

    from feast import FeatureStore

    from src.common.feast_utils import get_historical_features_chunked

    if not entity_input.exists():
        raise FileNotFoundError(f"{entity_input} not found - run `make seed-data` first.")
    spine = pd.read_parquet(entity_input, columns=[ENTITY_KEY, TIMESTAMP_FIELD, TARGET])
    spine[TIMESTAMP_FIELD] = pd.to_datetime(spine[TIMESTAMP_FIELD], utc=True)

    store = FeatureStore(repo_path=str(feast_repo))
    if verbose:
        print(f"Pulling {len(features)} features for {len(spine):,} entity rows from Feast ...")
    frame = get_historical_features_chunked(
        store, spine, list(features), employees_per_chunk=50, verbose=verbose
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(cache_path, index=False)
    return frame


def temporal_split(frame: pd.DataFrame, cutoff_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Strict chronological split: train `< cutoff`, validation `>= cutoff` (never random)."""
    cutoff = pd.Timestamp(cutoff_date, tz="UTC")
    ts = pd.to_datetime(frame[TIMESTAMP_FIELD], utc=True)
    train = frame.loc[ts < cutoff].reset_index(drop=True)
    valid = frame.loc[ts >= cutoff].reset_index(drop=True)
    if train.empty or valid.empty:
        raise ValueError(f"Cutoff {cutoff_date} produced an empty train or validation split.")
    if pd.to_datetime(train[TIMESTAMP_FIELD], utc=True).max() >= cutoff:
        raise AssertionError("Temporal split leaked validation rows into training.")
    return train, valid


def split_summary(df: pd.DataFrame) -> dict[str, float]:
    """Row count, positives, positive rate and unique churned employees of one split."""
    positives = int(df[TARGET].sum())
    return {
        "rows": len(df),
        "positives": positives,
        "positive_rate": positives / len(df) if len(df) else 0.0,
        "churned_employees": int(df.loc[df[TARGET] == 1, ENTITY_KEY].nunique()),
    }


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
def default_params(family: str) -> dict:
    """Hyperparameters used by the production training script (explored in the notebook)."""
    if family == "logreg":
        return {"C": 0.1, "class_weight": "balanced", "max_iter": 2000, "solver": "lbfgs"}
    if family == "lightgbm":
        return {
            "n_estimators": 500,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "max_depth": -1,
            "min_child_samples": 20,
            "subsample": 0.8,
            "subsample_freq": 1,
            "colsample_bytree": 0.8,
            "reg_lambda": 1.0,
            "class_weight": "balanced",
            "random_state": 42,
            "n_jobs": 4,
            "verbose": -1,
        }
    raise ValueError(f"Unknown model family {family!r}; expected one of {MODEL_FAMILIES}.")


def build_pipeline(
    family: str,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    params: dict | None = None,
):
    """Preprocessing (median imputation, scaling, one-hot) + classifier in one Pipeline.

    `SimpleImputer(strategy="median")` keeps inference robust when upstream data ships NULLs
    (e.g. 15% missing `enps_score` in T2).
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    params = dict(params or default_params(family))
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if family == "logreg":
        numeric_steps.append(("scale", StandardScaler()))
    preprocessor = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), list(numeric_features)),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        (
                            "onehot",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                list(categorical_features),
            ),
        ],
        verbose_feature_names_out=True,
    )

    if family == "logreg":
        classifier = LogisticRegression(**params)
    elif family == "lightgbm":
        from lightgbm import LGBMClassifier

        classifier = LGBMClassifier(**params)
    else:
        raise ValueError(f"Unknown model family {family!r}; expected one of {MODEL_FAMILIES}.")
    return Pipeline([("preprocess", preprocessor), ("model", classifier)])


# --------------------------------------------------------------------------------------
# Metrics & threshold
# --------------------------------------------------------------------------------------
def business_profit(y_true, y_pred) -> float:
    """`TP * 13,000 - FP * 2,000` EUR."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    return tp * RETENTION_SAVINGS_EUR - fp * INTERVENTION_COST_EUR


def best_threshold(y_true, proba, grid: Sequence[float] = THRESHOLD_GRID) -> tuple[float, float]:
    """Return `(threshold, profit)` that maximises business profit over `grid`."""
    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    best = (0.5, -np.inf)
    for threshold in grid:
        profit = business_profit(y_true, proba >= threshold)
        if profit > best[1]:
            best = (float(threshold), float(profit))
    return best


def evaluate(y_true, proba, threshold: float) -> dict[str, float]:
    """Validation metrics at a given decision threshold."""
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).astype(int)
    proba = np.asarray(proba, dtype=float)
    y_pred = (proba >= threshold).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "business_profit_eur": business_profit(y_true, y_pred),
        "true_positives": float(tp),
        "false_positives": float(fp),
        "false_negatives": float(fn),
        "flagged_rows": float(y_pred.sum()),
    }


@dataclass
class TrainedCandidate:
    """A fitted pipeline plus everything needed to log it to MLflow."""

    family: str
    pipeline: object
    params: dict
    threshold: float
    inner_threshold_profit: float
    metrics: dict[str, float]
    valid_proba: np.ndarray


def fit_candidate(
    family: str,
    train: pd.DataFrame,
    valid: pd.DataFrame,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    params: dict | None = None,
    tuning_days: int = THRESHOLD_TUNING_DAYS,
) -> TrainedCandidate:
    """Tune the threshold on the last `tuning_days` of `train`, refit on all of `train`.

    1. Inner chronological split of the *training* period (no validation rows involved).
    2. Pick the profit-maximising threshold on the inner holdout.
    3. Refit the same pipeline on the full training period and evaluate it on `valid`.
    """
    features = [*numeric_features, *categorical_features]
    params = dict(params or default_params(family))

    ts = pd.to_datetime(train[TIMESTAMP_FIELD], utc=True)
    inner_cutoff = ts.max().normalize() - pd.Timedelta(days=tuning_days - 1)
    inner_train, inner_holdout = train[ts < inner_cutoff], train[ts >= inner_cutoff]

    tuner = build_pipeline(family, numeric_features, categorical_features, params)
    tuner.fit(inner_train[features], inner_train[TARGET])
    threshold, inner_profit = best_threshold(
        inner_holdout[TARGET], tuner.predict_proba(inner_holdout[features])[:, 1]
    )

    pipeline = build_pipeline(family, numeric_features, categorical_features, params)
    pipeline.fit(train[features], train[TARGET])
    valid_proba = pipeline.predict_proba(valid[features])[:, 1]
    metrics = evaluate(valid[TARGET], valid_proba, threshold)
    return TrainedCandidate(
        family=family,
        pipeline=pipeline,
        params=params,
        threshold=threshold,
        inner_threshold_profit=inner_profit,
        metrics=metrics,
        valid_proba=valid_proba,
    )


def is_better(challenger: dict[str, float], champion: dict[str, float] | None) -> bool:
    """Champion gate: higher `business_profit_eur` wins, `roc_auc` breaks exact ties."""
    if champion is None:
        return True
    if challenger["business_profit_eur"] != champion["business_profit_eur"]:
        return challenger["business_profit_eur"] > champion["business_profit_eur"]
    return challenger["roc_auc"] > champion["roc_auc"]


# --------------------------------------------------------------------------------------
# Explainability
# --------------------------------------------------------------------------------------
def feature_importance(pipeline) -> pd.Series:
    """Importance per transformed feature (|coef| for LR, total gain for LightGBM)."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    if hasattr(model, "coef_"):
        values = np.abs(model.coef_.ravel())
    elif hasattr(model, "booster_"):
        values = model.booster_.feature_importance(importance_type="gain")
    else:
        values = model.feature_importances_
    clean = [name.split("__", 1)[-1] for name in names]
    return pd.Series(values, index=clean).sort_values(ascending=False)


def plot_feature_importance(importance: pd.Series, title: str, path: Path, top_n: int = 20):
    """Save a horizontal bar chart of the top-N features to `path` (PNG)."""
    from matplotlib.figure import Figure  # OO API: no global backend switch (safe in Jupyter)

    top = importance.head(top_n).iloc[::-1]
    fig = Figure(figsize=(8, max(3.0, 0.35 * len(top) + 1)))
    ax = fig.subplots()
    ax.barh(top.index, top.values, color="#3b6ea5")
    ax.set_title(title)
    ax.set_xlabel("importance")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    return path
