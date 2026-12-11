"""Feast Feature Store definitions for CorpTech Employee Churn (Milestone 1).

The offline table is produced by `src/01_build_features.py` (PySpark Window features) and
stored as a single Parquet file in MinIO. Feast reads it through the `file` (Dask) offline
store for point-in-time joins and materializes the latest values into Redis.

Apply with:
    feast -c feature_repo apply
"""

from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = "s3://feast-offline/features/employee_churn_features.parquet"
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
DEFAULT_FEATURE_TTL = timedelta(days=365)

FEATURE_VIEW_NAME = "employee_churn_features"
ENTITY_KEY = "emp_id"
TIMESTAMP_FIELD = "event_timestamp"
CREATED_TIMESTAMP_FIELD = "created_timestamp"

# Rolling behavioural features computed with PySpark Window functions (leak-free: the
# window only looks at the current row and earlier rows of the same employee).
ROLLING_FEATURES: list[str] = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]

# Profile & survey attributes passed through from the raw daily snapshot.
CATEGORICAL_FEATURES: list[str] = ["department", "seniority_level", "work_mode"]
NUMERIC_PROFILE_FEATURES: list[str] = [
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
]

ALL_FEATURES: list[str] = ROLLING_FEATURES + CATEGORICAL_FEATURES + NUMERIC_PROFILE_FEATURES

_INT_FEATURES = {"overtime_days_7d", "weekend_work_days_30d"}


def _dtype(name: str):
    if name in CATEGORICAL_FEATURES:
        return String
    if name in _INT_FEATURES:
        return Int64
    return Float64


employee = Entity(
    name=ENTITY_KEY,
    join_keys=[ENTITY_KEY],
    value_type=ValueType.STRING,
    description="CorpTech employee identifier (EMP_0001 ... EMP_1200).",
)

employee_features_source = FileSource(
    name="employee_churn_features_source",
    path=OFFLINE_FEATURES_URI,
    timestamp_field=TIMESTAMP_FIELD,
    created_timestamp_column=CREATED_TIMESTAMP_FIELD,
    s3_endpoint_override=S3_ENDPOINT_URL,
    description="Daily employee features engineered by src/01_build_features.py.",
)

employee_churn_features = FeatureView(
    name=FEATURE_VIEW_NAME,
    entities=[employee],
    ttl=DEFAULT_FEATURE_TTL,
    schema=[Field(name=ENTITY_KEY, dtype=String)]
    + [Field(name=name, dtype=_dtype(name)) for name in ALL_FEATURES],
    online=True,
    source=employee_features_source,
    description="Rolling 7d/30d behavioural features plus profile and pulse-survey attributes.",
    tags={"team": "people-analytics", "model": "corptech_employee_churn"},
)


def feature_refs() -> list[str]:
    """Return Feast feature references (`view:feature`) for every exposed feature."""
    return [f"{FEATURE_VIEW_NAME}:{name}" for name in ALL_FEATURES]
