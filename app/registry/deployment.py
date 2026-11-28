from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from app.registry.model_registry import get_champion, get_model


def _record_value(record: Any, key: str, default=None):
    if isinstance(record, dict):
        return record.get(key, default)
    try:
        return record[key]
    except (KeyError, TypeError, IndexError):
        return getattr(record, key, default)


def _load_record(record: Any) -> tuple[Any, dict]:
    if record is None:
        raise LookupError("The requested model was not found in the registry.")

    artifact_path = _record_value(record, "artifact_path")
    if not artifact_path:
        raise ValueError("The registry record has no artifact_path.")

    path = Path(str(artifact_path))
    if not path.is_file():
        # Fallback to checking data/models directory relative to PROJECT_ROOT
        project_root = Path(__file__).resolve().parents[2]
        alt_path = project_root / "data" / "models" / path.name
        if alt_path.is_file():
            path = alt_path
        else:
            raise FileNotFoundError(f"Model artifact does not exist: {path}")

    model = joblib.load(path)
    if not callable(getattr(model, "predict", None)):
        raise TypeError("The saved artifact does not expose a predict() method.")

    metadata = {
        "model_id": _record_value(record, "model_id"),
        "model_name": _record_value(record, "model_name", "Unknown model"),
        "version": _record_value(record, "version", "Unknown version"),
        "task_type": _record_value(record, "task_type"),
        "status": _record_value(record, "status"),
        "artifact_path": str(path),
        "metric_name": _record_value(record, "metric_name"),
        "metric_value": _record_value(record, "metric_value"),
    }
    return model, metadata


def load_registered_model(model_id: str, db_path=None) -> tuple[Any, dict]:
    """Load a model by its registry ID."""
    record = get_model(model_id, db_path=db_path)
    return _load_record(record)


def load_champion_model(task_type: str, db_path=None) -> tuple[Any, dict]:
    """Load the currently registered champion for a task type."""
    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be classification or regression.")
    record = get_champion(task_type, db_path=db_path)
    return _load_record(record)


def prepare_model_features(model: Any, X: pd.DataFrame) -> pd.DataFrame:
    """Validate and order incoming columns to match a fitted sklearn model."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Input features must be a pandas DataFrame.")
    if X.empty:
        raise ValueError("Input features are empty.")
    if X.columns.duplicated().any():
        raise ValueError("Input contains duplicate column names.")

    expected = getattr(model, "feature_names_in_", None)

    if expected is None and hasattr(model, "named_steps"):
        for step in model.named_steps.values():
            expected = getattr(step, "feature_names_in_", None)
            if expected is not None:
                break

    if expected is None:
        return X.copy()

    expected = [str(name) for name in expected]
    actual = [str(name) for name in X.columns]
    missing = [name for name in expected if name not in actual]

    if missing:
        raise ValueError(f"Required model features are missing: {missing}")

    return X.loc[:, expected].copy()


def predict_with_model(model: Any, X: pd.DataFrame) -> dict:
    """Run predictions and return a serializable result structure."""
    features = prepare_model_features(model, X)
    predictions = model.predict(features)

    result = {
        "predictions": pd.Series(predictions).reset_index(drop=True),
        "probabilities": None,
        "feature_count": int(features.shape[1]),
        "sample_count": int(features.shape[0]),
    }

    if callable(getattr(model, "predict_proba", None)):
        probabilities = model.predict_proba(features)
        classes = getattr(model, "classes_", None)
        columns = (
            [str(value) for value in classes]
            if classes is not None
            else [f"class_{index}" for index in range(probabilities.shape[1])]
        )
        result["probabilities"] = pd.DataFrame(
            probabilities, columns=columns
        )

    return result


def predict_with_registered_model(
    model_id: str,
    X: pd.DataFrame,
    db_path=None,
) -> dict:
    model, metadata = load_registered_model(model_id, db_path=db_path)
    result = predict_with_model(model, X)
    result["model"] = metadata
    return result

