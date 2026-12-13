"""Milestone 3: Decoupled batch inference using MLflow Registry (@champion).

The script knows nothing about training code, hyperparameters or artifact paths:
- the model is loaded only by its Registry URI (`--model-uri`, default
  `models:/corptech_employee_churn@champion`) through the generic `mlflow.pyfunc` flavor,
- the required input columns and their types come from the registered model *signature*,
- the decision threshold comes from the registered model *metadata*.

Steps:
1. Read the production batch (`--input`, e.g. `data/raw_T1_prod_normal.parquet`).
2. Recompute the rolling 7d/30d behavioural features with the shared PySpark window logic
   (`src.common.feature_engineering`, the same code that fed the Feast offline store).
3. Score with the champion -> `prediction` (0/1) and `prediction_proba` (churn probability).
4. Write entity keys, monitored input features, rolling features, predictions and
   `batch_name` / `model_uri` / `model_version` metadata to `--output` (Parquet).
"""

from __future__ import annotations

import argparse
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.types import DataType

from src.common.config import Settings
from src.common.feature_engineering import ENTITY_KEY, TIMESTAMP_FIELD, add_rolling_features
from src.common.spark_session import get_spark_session

DEFAULT_THRESHOLD = 0.5
METADATA_COLUMNS = ["batch_name", "model_uri", "model_version", "scored_at"]


def enrich_with_rolling_features(input_path: Path) -> pd.DataFrame:
    """Read a raw daily batch with PySpark and append the leak-free rolling features.

    Only rows of the batch itself are used (production has no access to future days);
    the first days of every employee therefore use partial windows, exactly as the first
    days of each employee did in the training table.
    """
    spark = get_spark_session(
        "batch-inference",
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    try:
        enriched = add_rolling_features(spark.read.parquet(str(input_path)))
        with tempfile.TemporaryDirectory(prefix="churn_batch_") as tmp_dir:
            local_path = str(Path(tmp_dir) / "batch.parquet")
            enriched.orderBy(ENTITY_KEY, TIMESTAMP_FIELD).write.mode("overwrite").parquet(
                local_path
            )
            pdf = pd.read_parquet(local_path)
    finally:
        spark.stop()

    ts = pd.to_datetime(pdf[TIMESTAMP_FIELD])
    pdf[TIMESTAMP_FIELD] = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
    return pdf.sort_values([ENTITY_KEY, TIMESTAMP_FIELD], kind="stable").reset_index(drop=True)


def model_input(batch: pd.DataFrame, model) -> pd.DataFrame:
    """Select and type-cast exactly the columns required by the model signature."""
    schema = model.metadata.get_input_schema()
    if schema is None:
        raise ValueError("Registered model has no input signature; cannot align features.")
    missing = [name for name in schema.input_names() if name not in batch.columns]
    if missing:
        raise ValueError(f"Batch is missing model input columns: {missing}")

    X = batch[schema.input_names()].copy()
    for spec in schema.inputs:
        if spec.type == DataType.string:
            X[spec.name] = X[spec.name].astype(str)
        elif spec.type in (DataType.double, DataType.float):
            X[spec.name] = X[spec.name].astype("float64")
        elif spec.type in (DataType.long, DataType.integer):
            X[spec.name] = X[spec.name].astype("int64")
    return X


def resolve_model_version(model_uri: str) -> str | None:
    """Return the registry version behind `models:/<name>@<alias>` or `models:/<name>/<v>`."""
    if not model_uri.startswith("models:/"):
        return None
    reference = model_uri.removeprefix("models:/")
    client = MlflowClient()
    try:
        if "@" in reference:
            name, alias = reference.split("@", 1)
            return str(client.get_model_version_by_alias(name, alias).version)
        name, _, version = reference.partition("/")
        return version or None
    except MlflowException:
        return None


def score(batch: pd.DataFrame, model_uri: str) -> pd.DataFrame:
    """Score an enriched batch with the registry model; returns batch + prediction columns."""
    model = mlflow.pyfunc.load_model(model_uri)
    threshold = float((model.metadata.metadata or {}).get("decision_threshold", DEFAULT_THRESHOLD))

    proba = np.asarray(model.predict(model_input(batch, model)), dtype="float64")
    proba = proba[:, 1] if proba.ndim == 2 else proba

    scored = batch.copy()
    scored["prediction_proba"] = proba
    scored["prediction"] = (proba >= threshold).astype("int32")
    scored["model_uri"] = model_uri
    scored["model_version"] = resolve_model_version(model_uri)
    scored["decision_threshold"] = threshold
    return scored


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> None:
    """Score a production batch using the @champion model from MLflow Registry."""
    if not input_path.exists():
        raise FileNotFoundError(f"{input_path} not found - run `make seed-data` first.")
    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)

    batch = enrich_with_rolling_features(input_path)
    scored = score(batch, model_uri)
    scored["batch_name"] = batch_name
    scored["scored_at"] = pd.Timestamp(datetime.now(timezone.utc))

    if scored["prediction_proba"].isna().any():
        raise RuntimeError("Model returned NaN probabilities.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    scored.to_parquet(output_path, index=False)

    nulls = scored.drop(columns=METADATA_COLUMNS).isna().sum()
    print(
        f"[{batch_name}] scored {len(scored):,} rows ({scored[ENTITY_KEY].nunique():,} employees) "
        f"with {model_uri} (v{scored['model_version'].iloc[0]}, "
        f"threshold {scored['decision_threshold'].iloc[0]:.2f})"
    )
    print(
        f"[{batch_name}] mean prediction_proba={scored['prediction_proba'].mean():.4f}, "
        f"flagged={int(scored['prediction'].sum()):,} ({scored['prediction'].mean():.2%}), "
        f"input NULLs={nulls[nulls > 0].to_dict()}"
    )
    print(f"[{batch_name}] wrote {output_path}")


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )
