from __future__ import annotations

from typing import Any
from numbers import Integral

import numpy as np
import pandas as pd


def _validate_dataframe(df: pd.DataFrame, name: str = "data") -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame.")
    if df.empty:
        raise ValueError(f"{name} must contain at least one row and one column.")
    if df.columns.duplicated().any():
        duplicates = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"{name} contains duplicate column names: {duplicates}")
    if len(df.columns) == 0:
        raise ValueError(f"{name} must contain at least one feature.")
    return df.copy()


def profile_dataframe(
    df: pd.DataFrame,
    high_cardinality_threshold: float = 0.90,
    minimum_rows_for_cardinality: int = 20,
) -> dict:
    """Build a detailed, non-mutating data-quality profile."""
    data = _validate_dataframe(df)

    if not 0 < high_cardinality_threshold <= 1:
        raise ValueError("high_cardinality_threshold must be in (0, 1].")

    row_count, column_count = data.shape
    column_profiles = []
    total_missing = int(data.isna().sum().sum())
    total_cells = int(row_count * column_count)
    duplicate_rows = int(data.duplicated().sum())

    for column in data.columns:
        series = data[column]
        missing_count = int(series.isna().sum())
        non_null = series.dropna()
        unique_count = int(non_null.nunique(dropna=True))
        unique_ratio = (
            float(unique_count / max(len(non_null), 1))
            if len(non_null) else 0.0
        )

        infinity_count = 0
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce")
            infinity_count = int(np.isinf(values.to_numpy(dtype=float)).sum())

        constant = unique_count <= 1 and len(non_null) > 0
        categorical = (
            not pd.api.types.is_numeric_dtype(series)
            or pd.api.types.is_bool_dtype(series)
        )
        high_cardinality = (
            categorical
            and row_count >= minimum_rows_for_cardinality
            and unique_ratio >= high_cardinality_threshold
            and unique_count > 10
        )

        column_profiles.append({
            "feature": str(column),
            "dtype": str(series.dtype),
            "rows": row_count,
            "missing_count": missing_count,
            "missing_pct": round(missing_count / row_count * 100, 2),
            "unique_count": unique_count,
            "unique_ratio": round(unique_ratio, 4),
            "infinity_count": infinity_count,
            "is_constant": bool(constant),
            "is_high_cardinality": bool(high_cardinality),
        })

    return {
        "row_count": int(row_count),
        "column_count": int(column_count),
        "total_cells": total_cells,
        "total_missing": total_missing,
        "missing_pct": round(total_missing / max(total_cells, 1) * 100, 2),
        "duplicate_rows": duplicate_rows,
        "duplicate_pct": round(duplicate_rows / row_count * 100, 2),
        "infinity_count": int(sum(
            item["infinity_count"] for item in column_profiles
        )),
        "constant_columns": [
            item["feature"] for item in column_profiles
            if item["is_constant"]
        ],
        "high_cardinality_columns": [
            item["feature"] for item in column_profiles
            if item["is_high_cardinality"]
        ],
        "columns": column_profiles,
    }


def compare_schemas(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    max_categories_per_feature: int = 10000,
) -> dict:
    """Compare feature names, dtypes and categorical values."""
    reference = _validate_dataframe(reference, "reference")
    current = _validate_dataframe(current, "current")

    if (
        isinstance(max_categories_per_feature, bool)
        or not isinstance(max_categories_per_feature, Integral)
        or max_categories_per_feature < 1
    ):
        raise ValueError(
            "max_categories_per_feature must be a positive integer."
        )

    ref_columns = list(reference.columns)
    current_columns = list(current.columns)

    missing_columns = [
        str(column) for column in ref_columns if column not in current_columns
    ]
    extra_columns = [
        str(column) for column in current_columns if column not in ref_columns
    ]

    dtype_changes = []
    unseen_categories = []

    for column in ref_columns:
        if column not in current.columns:
            continue

        ref_dtype = str(reference[column].dtype)
        current_dtype = str(current[column].dtype)

        if ref_dtype != current_dtype:
            dtype_changes.append({
                "feature": str(column),
                "reference_dtype": ref_dtype,
                "current_dtype": current_dtype,
            })

        ref_series = reference[column]
        current_series = current[column]

        categorical = (
            not pd.api.types.is_numeric_dtype(ref_series)
            or pd.api.types.is_bool_dtype(ref_series)
        )

        if categorical:
            ref_values = set(
                ref_series.dropna().astype(str).unique()[
                    :max_categories_per_feature
                ]
            )
            current_values = set(
                current_series.dropna().astype(str).unique()[
                    :max_categories_per_feature
                ]
            )
            unseen = sorted(current_values - ref_values)
            if unseen:
                unseen_categories.append({
                    "feature": str(column),
                    "unseen_count": len(unseen),
                    "examples": unseen[:10],
                    "truncated": len(unseen) > 10,
                })

    return {
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "dtype_changes": dtype_changes,
        "unseen_categories": unseen_categories,
        "schema_matches": not (
            missing_columns or extra_columns or dtype_changes
        ),
    }


def validate_dataframe(
    df: pd.DataFrame,
    reference: pd.DataFrame | None = None,
) -> dict:
    """Return actionable validation findings without changing the data."""
    data = _validate_dataframe(df)
    profile = profile_dataframe(data)
    issues = []

    for item in profile["columns"]:
        if item["missing_count"] > 0:
            issues.append({
                "severity": "WARNING",
                "code": "MISSING_VALUES",
                "feature": item["feature"],
                "message": (
                    f"{item['missing_count']} missing values "
                    f"({item['missing_pct']:.2f}%)."
                ),
            })

        if item["infinity_count"] > 0:
            issues.append({
                "severity": "CRITICAL",
                "code": "INFINITE_VALUES",
                "feature": item["feature"],
                "message": f"{item['infinity_count']} infinite values found.",
            })

        if item["is_constant"]:
            issues.append({
                "severity": "WARNING",
                "code": "CONSTANT_FEATURE",
                "feature": item["feature"],
                "message": "Feature contains only one non-null value.",
            })

        if item["is_high_cardinality"]:
            issues.append({
                "severity": "WARNING",
                "code": "HIGH_CARDINALITY",
                "feature": item["feature"],
                "message": (
                    "Categorical feature has a very high proportion "
                    "of unique values."
                ),
            })

    if profile["duplicate_rows"] > 0:
        issues.append({
            "severity": "WARNING",
            "code": "DUPLICATE_ROWS",
            "feature": "",
            "message": f"{profile['duplicate_rows']} duplicate rows found.",
        })

    schema = None
    if reference is not None:
        schema = compare_schemas(reference, data)

        for column in schema["missing_columns"]:
            issues.append({
                "severity": "CRITICAL",
                "code": "MISSING_FEATURE",
                "feature": column,
                "message": "A reference feature is absent from current data.",
            })

        for column in schema["extra_columns"]:
            issues.append({
                "severity": "WARNING",
                "code": "EXTRA_FEATURE",
                "feature": column,
                "message": "Current data contains an unexpected feature.",
            })

        for item in schema["dtype_changes"]:
            issues.append({
                "severity": "WARNING",
                "code": "DTYPE_CHANGED",
                "feature": item["feature"],
                "message": (
                    f"Data type changed from {item['reference_dtype']} "
                    f"to {item['current_dtype']}."
                ),
            })

        for item in schema["unseen_categories"]:
            issues.append({
                "severity": "WARNING",
                "code": "UNSEEN_CATEGORY",
                "feature": item["feature"],
                "message": (
                    f"{item['unseen_count']} previously unseen category "
                    f"values found."
                ),
            })

    return {
        "profile": profile,
        "schema": schema,
        "issues": issues,
        "critical_count": sum(
            issue["severity"] == "CRITICAL" for issue in issues
        ),
        "warning_count": sum(
            issue["severity"] == "WARNING" for issue in issues
        ),
    }


def calculate_quality_score(validation: dict) -> dict:
    """Calculate a transparent heuristic score from 0 to 100."""
    if not isinstance(validation, dict) or "profile" not in validation:
        raise ValueError("validation must contain a profile.")

    profile = validation["profile"]
    score = 100.0

    missing_pct = float(profile.get("missing_pct", 0.0))
    duplicate_pct = float(profile.get("duplicate_pct", 0.0))
    infinity_count = int(profile.get("infinity_count", 0))
    constant_count = len(profile.get("constant_columns", []))
    high_cardinality_count = len(
        profile.get("high_cardinality_columns", [])
    )

    score -= min(25.0, missing_pct * 1.0)
    score -= min(15.0, duplicate_pct * 1.5)
    score -= min(30.0, infinity_count * 5.0)
    score -= min(10.0, constant_count * 2.0)
    score -= min(10.0, high_cardinality_count * 2.0)

    schema = validation.get("schema")
    if schema:
        score -= min(20.0, len(schema["missing_columns"]) * 10.0)
        score -= min(5.0, len(schema["extra_columns"]) * 2.0)
        score -= min(10.0, len(schema["dtype_changes"]) * 2.0)
        score -= min(10.0, len(schema["unseen_categories"]) * 2.0)

    score = max(0.0, min(100.0, score))

    if score >= 90:
        label = "EXCELLENT"
    elif score >= 75:
        label = "GOOD"
    elif score >= 50:
        label = "NEEDS ATTENTION"
    else:
        label = "POOR"

    return {
        "score": round(score, 2),
        "label": label,
        "penalties": {
            "missing_values": round(min(25.0, missing_pct), 2),
            "duplicate_rows": round(min(15.0, duplicate_pct * 1.5), 2),
            "infinite_values": round(min(30.0, infinity_count * 5.0), 2),
            "constant_features": round(min(10.0, constant_count * 2.0), 2),
            "high_cardinality": round(min(10.0, high_cardinality_count * 2.0), 2),
        },
        "is_heuristic": True,
    }


def inspect_dataset(
    df: pd.DataFrame,
    reference: pd.DataFrame | None = None,
) -> dict:
    validation = validate_dataframe(df, reference=reference)
    score = calculate_quality_score(validation)
    return {
        **validation,
        "quality_score": score,
    }
