from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def _validate_features(X: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if X.empty:
        raise ValueError("X must contain at least one row and one feature.")
    if X.columns.duplicated().any():
        raise ValueError("X contains duplicate feature names.")
    if X.isna().all(axis=0).any():
        bad = X.columns[X.isna().all(axis=0)].tolist()
        raise ValueError(f"These features contain only missing values: {bad}")
    return X.copy()


def _prediction_score(model: Any, row: pd.DataFrame) -> tuple[float, str]:
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(row))
        if probabilities.ndim == 2 and probabilities.shape[1] > 0:
            index = int(np.argmax(probabilities[0]))
            classes = getattr(model, "classes_", None)
            label = str(classes[index]) if classes is not None else str(index)
            return float(probabilities[0, index]), label

    prediction = np.asarray(model.predict(row)).reshape(-1)
    value = prediction[0]
    try:
        return float(value), str(value)
    except (TypeError, ValueError):
        return float(hash(str(value)) % 100000) / 100000.0, str(value)


def _replacement_value(series: pd.Series) -> Any:
    non_null = series.dropna()
    if non_null.empty:
        return None
    if pd.api.types.is_numeric_dtype(series):
        return float(non_null.median())
    modes = non_null.mode(dropna=True)
    return modes.iloc[0] if not modes.empty else non_null.iloc[0]


def explain_prediction(
    model: Any,
    row: pd.DataFrame,
    background: pd.DataFrame | None = None,
) -> dict:
    """Estimate local feature effects by replacing one feature at a time.

    Positive impact means the replacement lowered the selected prediction
    score; negative impact means it raised that score.
    """
    row = _validate_features(row).iloc[[0]].copy()

    if background is None or background.empty:
        background = row
    else:
        background = _validate_features(background)

    missing = [column for column in row.columns if column not in background.columns]
    if missing:
        raise ValueError(f"Background data is missing features: {missing}")

    baseline_score, predicted_label = _prediction_score(model, row)
    impacts = []

    for column in row.columns:
        replacement = _replacement_value(background[column])
        changed = row.copy()
        if replacement is not None:
            changed.loc[:, column] = replacement

        changed_score, _ = _prediction_score(model, changed)
        impacts.append({
            "feature": str(column),
            "value": str(row.iloc[0][column]),
            "replacement_value": str(replacement),
            "impact": float(baseline_score - changed_score),
        })

    impacts.sort(key=lambda item: abs(item["impact"]), reverse=True)

    return {
        "prediction": predicted_label,
        "baseline_score": baseline_score,
        "method": "One-feature-at-a-time replacement",
        "interpretation": (
            "Positive impact: replacing this feature lowered the selected "
            "prediction score. Negative impact: replacing it raised the score. "
            "These are approximate, model-specific effects, not causal effects."
        ),
        "feature_impacts": impacts,
    }


def explain_global_importance(
    model: Any,
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Calculate model-agnostic permutation importance on labelled data."""
    X = _validate_features(X)
    y = pd.Series(y).reset_index(drop=True)

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows.")
    if len(X) < 2:
        raise ValueError("At least two labelled rows are required.")
    if n_repeats < 1:
        raise ValueError("n_repeats must be at least 1.")

    result = permutation_importance(
        model,
        X,
        y,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )

    output = pd.DataFrame({
        "feature": X.columns.astype(str),
        "importance_mean": result.importances_mean,
        "importance_std": result.importances_std,
    })
    output["importance_mean"] = output["importance_mean"].astype(float)
    output["importance_std"] = output["importance_std"].astype(float)
    return output.sort_values(
        "importance_mean", ascending=False
    ).reset_index(drop=True)
