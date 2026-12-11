"""Helpers for memory-safe Feast historical retrieval with the `file` (Dask) offline store."""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

DEFAULT_EMPLOYEES_PER_CHUNK = 25


def get_historical_features_chunked(
    store,
    entity_df: pd.DataFrame,
    features: Sequence[str],
    entity_key: str = "emp_id",
    timestamp_field: str = "event_timestamp",
    employees_per_chunk: int = DEFAULT_EMPLOYEES_PER_CHUNK,
    verbose: bool = False,
) -> pd.DataFrame:
    """Run `store.get_historical_features` in chunks of employees.

    The Dask offline store joins every entity row with *all* feature rows of the same
    employee before filtering by timestamp (rows x days per employee). On the full T0 spine
    (~211k rows, ~180 days each) this needs tens of millions of intermediate rows, so we
    split the spine by employee. The point-in-time semantics are unchanged because each
    employee's rows only ever join with that employee's features.

    Returns the joined frame in the original row order of `entity_df`.
    """
    if entity_df.empty:
        raise ValueError("entity_df is empty")

    spine = entity_df.reset_index(drop=True).copy()
    spine["__row_id"] = range(len(spine))
    employees = spine[entity_key].drop_duplicates().tolist()

    parts: list[pd.DataFrame] = []
    for start in range(0, len(employees), employees_per_chunk):
        chunk_ids = employees[start : start + employees_per_chunk]
        chunk = spine[spine[entity_key].isin(chunk_ids)]
        joined = store.get_historical_features(entity_df=chunk, features=list(features)).to_df()
        parts.append(joined)
        done = min(start + employees_per_chunk, len(employees))
        if verbose and (done == len(employees) or (start // employees_per_chunk) % 10 == 9):
            print(f"    retrieved {done}/{len(employees)} employees", flush=True)

    result = pd.concat(parts, ignore_index=True).sort_values("__row_id", kind="stable")
    if len(result) != len(spine):
        raise RuntimeError(f"Historical retrieval changed row count: {len(spine)} -> {len(result)}")
    result = result.drop(columns="__row_id").reset_index(drop=True)
    result[timestamp_field] = pd.to_datetime(result[timestamp_field], utc=True)
    return result
