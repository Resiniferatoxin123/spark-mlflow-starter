"""Shared leak-free PySpark rolling feature logic (used by training *and* inference).

Milestone 1 (`src/01_build_features.py`) writes these features to the Feast offline store,
Milestone 3 (`src/03_batch_inference.py`) recomputes exactly the same features on incoming
production batches. Keeping the definition in one place prevents training/serving skew.
"""

from __future__ import annotations

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

ENTITY_KEY = "emp_id"
TIMESTAMP_FIELD = "event_timestamp"

OVERTIME_HOURS_THRESHOLD = 9.0
WINDOW_7D_ROWS = 7
WINDOW_30D_ROWS = 30

ROLLING_FEATURE_NAMES: tuple[str, ...] = (
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
)


def add_rolling_features(df: DataFrame) -> DataFrame:
    """Append the 5 rolling behavioural features to a daily employee snapshot.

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
    )
