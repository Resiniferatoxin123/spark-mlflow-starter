"""Milestone 2: Leak-free training via Feast, MLflow tracking & @champion promotion.

Pipeline:
1. Load the labeled entity spine `(emp_id, event_timestamp, churned_within_30d)` from
   `--entity-input` (`data/raw_T0_train.parquet`).
2. Pull point-in-time-correct features via `FeatureStore.get_historical_features(...)`.
3. Split strictly by time with `--cutoff-date` (train `<` cutoff, validation `>=` cutoff).
4. Train every model family explored in `notebooks/sandbox.ipynb` (Logistic Regression
   baseline and LightGBM) inside a scikit-learn `Pipeline` (median imputation, one-hot).
   The decision threshold is tuned for business profit on the last 30 days of the
   *training* period, so validation metrics stay unbiased.
5. Log params, `roc_auc` / `f1` / `business_profit_eur` (+ extras), a feature-importance PNG
   and the model signature (`mlflow.models.infer_signature`) to MLflow - one run per family.
6. Automated champion gate: the best challenger is compared against the current
   `models:/<model_name>@<champion_alias>` re-scored on the *same* validation rows. Only if
   the challenger earns more business profit (ROC-AUC breaks ties) is it registered and the
   alias moved with `MlflowClient().set_registered_model_alias(...)`.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from mlflow.types import DataType

from feature_repo.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_PROFILE_FEATURES,
    ROLLING_FEATURES,
    feature_refs,
)
from src.common import modeling
from src.common.config import Settings
from src.common.modeling import TARGET, TrainedCandidate

NUMERIC_FEATURES: list[str] = [*ROLLING_FEATURES, *NUMERIC_PROFILE_FEATURES]
MODEL_FEATURES: list[str] = [*NUMERIC_FEATURES, *CATEGORICAL_FEATURES]
GATE_METRICS = ("business_profit_eur", "roc_auc", "f1")


def _prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model input frame with stable dtypes: float64 numerics, str categories.

    Day counts are cast to float64 as well so the MLflow signature accepts NaN at serving time.
    """
    X = df[MODEL_FEATURES].copy()
    for column in NUMERIC_FEATURES:
        X[column] = X[column].astype("float64")
    for column in CATEGORICAL_FEATURES:
        X[column] = X[column].astype(str)
    return X


def _skops_trusted_types(pipeline) -> list[str]:
    """Types skops does not trust by default but our own fitted pipeline legitimately uses.

    MLflow 3 serialises scikit-learn models with `skops` (no arbitrary pickle code). The
    list is derived from *our* freshly fitted object and stored with the model.
    """
    import skops.io

    return sorted(skops.io.get_untrusted_types(data=skops.io.dumps(pipeline)))


def log_candidate(
    candidate: TrainedCandidate,
    X_train: pd.DataFrame,
    split_info: dict,
    cutoff_date: str,
) -> tuple[str, str]:
    """Log one trained candidate to the active MLflow experiment.

    Returns `(run_id, logged_model_uri)`.
    """
    run_name = f"{candidate.family}-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(
            {
                "model_family": candidate.family,
                "pipeline": "src/02_train_model.py",
                "feature_source": "feast:get_historical_features",
            }
        )
        mlflow.log_params({f"model__{k}": v for k, v in candidate.params.items()})
        mlflow.log_params(
            {
                "model_family": candidate.family,
                "cutoff_date": cutoff_date,
                "split_strategy": "chronological (train < cutoff <= valid)",
                "threshold_tuning": f"last {modeling.THRESHOLD_TUNING_DAYS}d of train period",
                "decision_threshold": candidate.threshold,
                "n_features": len(MODEL_FEATURES),
                "feature_list": ",".join(MODEL_FEATURES),
                "categorical_features": ",".join(CATEGORICAL_FEATURES),
                **{f"split__{k}": v for k, v in split_info.items()},
            }
        )
        mlflow.log_metrics(candidate.metrics)
        mlflow.log_metric("inner_holdout_business_profit_eur", candidate.inner_threshold_profit)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            importance = modeling.feature_importance(candidate.pipeline)
            png = modeling.plot_feature_importance(
                importance,
                f"{candidate.family} feature importance",
                tmp_dir / f"feature_importance_{candidate.family}.png",
            )
            mlflow.log_artifact(str(png), artifact_path="plots")
            importance.to_frame("importance").to_csv(tmp_dir / "feature_importance.csv")
            mlflow.log_artifact(str(tmp_dir / "feature_importance.csv"), artifact_path="plots")

        example = X_train.sample(n=min(200, len(X_train)), random_state=7)
        signature = infer_signature(example, candidate.pipeline.predict_proba(example))
        model_info = mlflow.sklearn.log_model(
            sk_model=candidate.pipeline,
            name="model",
            signature=signature,
            input_example=example.head(5),
            skops_trusted_types=_skops_trusted_types(candidate.pipeline),
            pyfunc_predict_fn="predict_proba",
            metadata={
                "decision_threshold": candidate.threshold,
                "positive_class_column": 1,
                "model_family": candidate.family,
                "output": "predict_proba -> [:, 1] is P(churned_within_30d = 1)",
            },
        )
    return run.info.run_id, model_info.model_uri


def score_registered_model(model_uri: str, valid: pd.DataFrame) -> dict[str, float] | None:
    """Re-score an existing registry model on the current validation rows (fair comparison)."""
    try:
        model = mlflow.pyfunc.load_model(model_uri)
    except MlflowException:
        return None
    input_names = model.metadata.get_input_schema().input_names()
    missing = sorted(set(input_names) - set(valid.columns))
    if missing:
        print(f"  champion expects unknown columns {missing}; cannot re-score it")
        return None
    threshold = float((model.metadata.metadata or {}).get("decision_threshold", 0.5))
    X = _prepare_features(valid)[input_names]
    for spec in model.metadata.get_input_schema().inputs:  # follow the champion's own schema
        if spec.type == DataType.long and not X[spec.name].isna().any():
            X[spec.name] = X[spec.name].astype("int64")
    try:
        proba = np.asarray(model.predict(X))
    except MlflowException as exc:
        print(f"  champion could not be re-scored ({exc.__class__.__name__})")
        return None
    proba = proba[:, 1] if proba.ndim == 2 else proba
    return modeling.evaluate(valid[TARGET], proba, threshold)


def champion_gate(
    client: MlflowClient,
    model_name: str,
    champion_alias: str,
    challenger_run_id: str,
    challenger_model_uri: str,
    challenger: TrainedCandidate,
    valid: pd.DataFrame,
) -> bool:
    """Register + alias the challenger only if it beats the current champion."""
    champion_uri = f"models:/{model_name}@{champion_alias}"
    champion_metrics: dict[str, float] | None = None
    champion_version = None
    try:
        champion_version = client.get_model_version_by_alias(model_name, champion_alias)
    except MlflowException:
        print(f"No existing {champion_uri} -> first challenger becomes champion.")
    if champion_version is not None:
        champion_metrics = score_registered_model(champion_uri, valid)
        if champion_metrics is None:  # fall back to the metrics stored at promotion time
            champion_metrics = {
                k: float(champion_version.tags.get(k, "-inf")) for k in GATE_METRICS
            }
        print(
            f"Current champion v{champion_version.version}: "
            + ", ".join(f"{k}={champion_metrics[k]:,.4f}" for k in GATE_METRICS)
        )

    promote = modeling.is_better(challenger.metrics, champion_metrics)
    with mlflow.start_run(run_id=challenger_run_id):
        mlflow.set_tag("champion_gate", "promoted" if promote else "rejected")
        if champion_metrics is not None:
            mlflow.log_metrics({f"champion_{k}": champion_metrics[k] for k in GATE_METRICS})
            if champion_version is not None:
                mlflow.set_tag("compared_with_champion_version", champion_version.version)

    if not promote:
        print(
            f"Challenger {challenger.family} (profit "
            f"{challenger.metrics['business_profit_eur']:,.0f} EUR) does not beat the champion "
            "-> not registered, @champion unchanged."
        )
        return False

    version = mlflow.register_model(challenger_model_uri, model_name)
    tags = {
        "model_family": challenger.family,
        "decision_threshold": str(challenger.threshold),
        "source_run_id": challenger_run_id,
        **{k: str(challenger.metrics[k]) for k in GATE_METRICS},
    }
    for key, value in tags.items():
        client.set_model_version_tag(model_name, version.version, key, value)
    client.set_registered_model_alias(model_name, champion_alias, version.version)
    client.update_registered_model(
        model_name,
        description=(
            "CorpTech 30-day employee churn classifier. Input = Feast feature view "
            "`employee_churn_features`; pyfunc output = predict_proba, the positive class "
            "probability is column 1; decision threshold stored in model metadata."
        ),
    )
    print(
        f"Promoted {challenger.family} as {model_name} v{version.version} -> @{champion_alias} "
        f"(profit {challenger.metrics['business_profit_eur']:,.0f} EUR, "
        f"roc_auc {challenger.metrics['roc_auc']:.4f})"
    )
    return True


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
    families: tuple[str, ...] = modeling.MODEL_FAMILIES,
    cache_path: Path | None = None,
) -> None:
    """Train model using Feast historical features and promote @champion in MLflow."""
    settings = Settings.from_env()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()

    frame = modeling.load_training_frame(entity_input, feast_repo, feature_refs(), cache_path)
    train, valid = modeling.temporal_split(frame, cutoff_date)
    train_info, valid_info = modeling.split_summary(train), modeling.split_summary(valid)
    for name, info in (("train", train_info), ("valid", valid_info)):
        print(
            f"{name:<5}: {info['rows']:,} rows, {info['positives']:,} positives "
            f"({info['positive_rate']:.2%}), {info['churned_employees']} churned employees"
        )
    split_info = {
        **{f"train_{k}": v for k, v in train_info.items()},
        **{f"valid_{k}": v for k, v in valid_info.items()},
    }

    X_train = _prepare_features(train)
    train_ready = pd.concat([X_train, train[[modeling.TIMESTAMP_FIELD, TARGET]]], axis=1)
    valid_ready = pd.concat(
        [_prepare_features(valid), valid[[modeling.TIMESTAMP_FIELD, TARGET]]], axis=1
    )

    results: list[tuple[TrainedCandidate, str, str]] = []
    for family in families:
        candidate = modeling.fit_candidate(
            family, train_ready, valid_ready, NUMERIC_FEATURES, CATEGORICAL_FEATURES
        )
        run_id, model_uri = log_candidate(candidate, X_train, split_info, cutoff_date)
        results.append((candidate, run_id, model_uri))
        print(
            f"[{family:<8}] threshold={candidate.threshold:.2f} "
            + " ".join(f"{k}={candidate.metrics[k]:,.4f}" for k in GATE_METRICS)
            + f"  (run {run_id})"
        )

    best, best_run_id, best_model_uri = max(
        results, key=lambda r: (r[0].metrics["business_profit_eur"], r[0].metrics["roc_auc"])
    )
    print(f"Best challenger this run: {best.family}")
    champion_gate(
        client, model_name, champion_alias, best_run_id, best_model_uri, best, valid_ready
    )
    print(json.dumps({"best_family": best.family, **best.metrics}, indent=2))


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    parser.add_argument(
        "--families",
        default=",".join(modeling.MODEL_FAMILIES),
        help="Comma-separated model families to train (default: logreg,lightgbm).",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=None,
        help="Optional Parquet cache for the Feast training frame (reused when it exists).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
        families=tuple(f.strip() for f in args.families.split(",") if f.strip()),
        cache_path=args.cache_path,
    )
