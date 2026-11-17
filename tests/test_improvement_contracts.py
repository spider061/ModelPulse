import numpy as np
import pandas as pd
import joblib

from sklearn.datasets import make_regression, load_iris
from sklearn.linear_model import LogisticRegression

from app.adapters.sklearn_adapter import SklearnAdapter
from app.evaluation.evaluator import ModelEvaluator
from app.monitoring.drift import DriftDetector
from app.training.trainer import CandidateTrainer


def test_adapter_handles_reordered_columns(tmp_path):
    X = pd.DataFrame({
        "feature_a": [0, 1, 2, 3, 4, 5],
        "feature_b": [5, 4, 3, 2, 1, 0],
    })
    y = [0, 0, 0, 1, 1, 1]

    model = LogisticRegression().fit(X, y)
    model_path = tmp_path / "model.pkl"
    joblib.dump(model, model_path)

    adapter = SklearnAdapter(
        str(model_path),
        expected_features=["feature_a", "feature_b"],
        model_name="TestModel",
    )

    normal_predictions = adapter.predict(X)
    reordered_predictions = adapter.predict(X[["feature_b", "feature_a"]])

    assert np.array_equal(
        normal_predictions.to_numpy(),
        reordered_predictions.to_numpy(),
    )


def test_evaluator_supports_multiclass_classification():
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = pd.Series(iris.target)

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)

    result = ModelEvaluator().evaluate(
        model, X, y, task_type="classification"
    )

    assert "error" not in result
    assert "accuracy" in result["metrics"]
    assert "f1_score" in result["metrics"]


def test_drift_detector_handles_empty_new_data():
    reference = pd.DataFrame({
        "measurement": [1, 2, 3, 4, 5, 6]
    })
    new_data = pd.DataFrame({
        "measurement": pd.Series([], dtype=float)
    })

    report = DriftDetector().detect(reference, new_data)

    detail = report["feature_details"]["measurement"]

    assert detail.get("status") == "ERROR"
    assert report["overall_drift_detected"] is not True


def test_trainer_supports_regression(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    X_values, y_values = make_regression(
        n_samples=100,
        n_features=4,
        noise=5,
        random_state=42,
    )

    X = pd.DataFrame(X_values, columns=[
        "feature_1", "feature_2", "feature_3", "feature_4"
    ])
    y = pd.Series(y_values)

    trainer = CandidateTrainer(random_state=42)
    result = trainer.train_candidates(
        X, y, task_type="regression"
    )

    assert len(result["candidates"]) > 0
    assert result["best_candidate"] is not None


def test_drift_detector_preserves_empty_incoming_batch_error_report():
    reference = pd.DataFrame({"measurement": list(range(30))})
    new_data = pd.DataFrame({
        "measurement": pd.Series([], dtype=float)
    })

    report = DriftDetector().detect(reference, new_data)

    assert report["feature_details"]["measurement"]["status"] == "ERROR"
    assert report["overall_drift_detected"] is not True
