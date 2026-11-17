import joblib
import numpy as np
import pandas as pd
import pytest

from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.explainability.explainer import (
    explain_global_importance,
    explain_prediction,
)
from app.registry.deployment import (
    load_registered_model,
    predict_with_model,
)
from app.registry.model_registry import register_model


@pytest.fixture
def fitted_model(tmp_path):
    X_values, y_values = make_classification(
        n_samples=100,
        n_features=4,
        n_informative=3,
        n_redundant=0,
        random_state=42,
    )
    X = pd.DataFrame(
        X_values,
        columns=["feature_a", "feature_b", "feature_c", "feature_d"],
    )
    y = pd.Series(y_values)

    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=20,
            random_state=42,
        )),
    ])
    model.fit(X, y)

    artifact = tmp_path / "model.joblib"
    joblib.dump(model, artifact)
    return model, X, y, artifact


def test_individual_explanation_returns_all_features(fitted_model):
    model, X, _, _ = fitted_model
    result = explain_prediction(model, X.iloc[[0]], background=X.head(20))

    assert len(result["feature_impacts"]) == X.shape[1]
    assert result["prediction"] in {"0", "1"}
    assert all(
        isinstance(item["impact"], float)
        for item in result["feature_impacts"]
    )


def test_global_importance_is_sorted_and_finite(fitted_model):
    model, X, y, _ = fitted_model
    result = explain_global_importance(model, X, y, n_repeats=2)

    assert list(result.columns) == [
        "feature", "importance_mean", "importance_std"
    ]
    assert len(result) == X.shape[1]
    assert np.isfinite(result["importance_mean"]).all()
    assert result["importance_mean"].tolist() == sorted(
        result["importance_mean"].tolist(), reverse=True
    )


def test_global_importance_rejects_length_mismatch(fitted_model):
    model, X, y, _ = fitted_model
    with pytest.raises(ValueError, match="same number of rows"):
        explain_global_importance(model, X, y.iloc[:-1])


def test_prediction_reorders_features_and_returns_probabilities(fitted_model):
    model, X, _, _ = fitted_model
    reversed_X = X[["feature_d", "feature_c", "feature_b", "feature_a"]]
    result = predict_with_model(model, reversed_X.head(5))

    assert len(result["predictions"]) == 5
    assert result["probabilities"] is not None
    assert result["feature_count"] == 4


def test_prediction_rejects_missing_required_features(fitted_model):
    model, X, _, _ = fitted_model
    incomplete = X.drop(columns=["feature_a"])

    with pytest.raises(ValueError, match="missing"):
        predict_with_model(model, incomplete.head(2))


def test_registered_model_loads_and_predicts(fitted_model, tmp_path):
    _, X, _, artifact = fitted_model
    db = tmp_path / "registry.db"

    register_model(
        "Phase2 Test Model",
        "v1",
        artifact,
        "classification",
        db_path=db,
    )

    from app.registry.model_registry import list_models
    records = list_models(db_path=db)
    assert len(records) == 1

    record = records[0]
    model_id = record["model_id"] if isinstance(record, dict) else record["model_id"]

    loaded, metadata = load_registered_model(model_id, db_path=db)
    result = predict_with_model(loaded, X.head(3))

    assert metadata["model_name"] == "Phase2 Test Model"
    assert len(result["predictions"]) == 3
