from pathlib import Path

import joblib
import pandas as pd

from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

from app.training.trainer import CandidateTrainer
from app.monitoring.drift import DriftDetector
from app.evaluation.evaluator import ModelEvaluator
from app.training.retraining import run_evidence_based_retraining
from app.registry.model_registry import list_models


def candidates_from(result):
    candidates = result.get("candidates", [])

    if isinstance(candidates, dict):
        return list(candidates.items())

    if isinstance(candidates, list):
        return [
            (item.get("model_name", f"candidate_{i}"), item)
            for i, item in enumerate(candidates)
        ]

    raise TypeError("Unexpected candidate format.")


def test_classification_training_evaluation_and_drift(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    values, labels = make_classification(
        n_samples=160,
        n_features=8,
        n_informative=4,
        n_redundant=2,
        random_state=42,
    )

    X = pd.DataFrame(values, columns=[f"feature_{i}" for i in range(8)])
    y = pd.Series(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    result = CandidateTrainer().train_candidates(
        X_train,
        y_train,
        task_type="classification",
    )

    candidates = candidates_from(result)

    valid = [
        (name, item)
        for name, item in candidates
        if item.get("model_path")
        and Path(item["model_path"]).is_file()
    ]

    assert valid

    model = joblib.load(valid[0][1]["model_path"])

    metrics = ModelEvaluator().evaluate(
        model,
        X_test,
        y_test,
        task_type="classification",
    )

    assert isinstance(metrics, dict)
    assert metrics

    shifted = X_test.copy()
    shifted["feature_0"] = shifted["feature_0"] + 3

    drift = DriftDetector().detect(X_train, shifted)

    assert isinstance(drift, dict)


def test_regression_training_and_evaluation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    values, labels = make_regression(
        n_samples=160,
        n_features=8,
        n_informative=6,
        noise=10,
        random_state=42,
    )

    X = pd.DataFrame(values, columns=[f"feature_{i}" for i in range(8)])
    y = pd.Series(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    result = CandidateTrainer().train_candidates(
        X_train,
        y_train,
        task_type="regression",
    )

    candidates = candidates_from(result)

    valid = [
        item
        for _, item in candidates
        if item.get("model_path")
        and Path(item["model_path"]).is_file()
    ]

    assert valid

    model = joblib.load(valid[0]["model_path"])

    metrics = ModelEvaluator().evaluate(
        model,
        X_test,
        y_test,
        task_type="regression",
    )

    assert isinstance(metrics, dict)
    assert metrics


def test_retraining_registration_and_safeguard(tmp_path):
    values, labels = make_classification(
        n_samples=100,
        n_features=6,
        n_informative=3,
        n_redundant=1,
        random_state=42,
    )

    X = pd.DataFrame(values, columns=[f"feature_{i}" for i in range(6)])
    y = pd.Series(labels)

    class NoTraining:
        def train_candidates(self, *args, **kwargs):
            raise AssertionError("Training must not run.")

    skipped = run_evidence_based_retraining(
        decision={"action": "MONITOR_CLOSELY"},
        X=X,
        y=y,
        task_type="classification",
        trainer=NoTraining(),
        db_path=tmp_path / "safeguard.db",
    )

    assert skipped["status"] == "SKIPPED"

    result = run_evidence_based_retraining(
        decision={"action": "TRIGGER_RETRAIN"},
        X=X,
        y=y,
        task_type="classification",
        trainer=CandidateTrainer(),
        min_samples=40,
        db_path=tmp_path / "registry.db",
    )

    assert result["status"] == "COMPLETED"
    assert result["registered_models"]
    assert result["promoted_model"] is None

    registered = list_models(db_path=tmp_path / "registry.db")
    assert len(registered) >= 1
