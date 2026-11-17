import joblib
import numpy as np
import pandas as pd

from app.training.trainer import CandidateTrainer


def test_classification_trainer_accepts_mixed_features_and_missing_values(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    X = pd.DataFrame({
        "age": [20, 30, np.nan, 40, 25, 35, 45, 50, 28, 38,
                22, 32, 42, 52, 27, 37, 47, 57, 29, 39],
        "city": ["A", "B", "A", None, "B"] * 4
    })
    y = pd.Series([0, 1] * 10)

    trainer = CandidateTrainer(random_state=42)
    result = trainer.train_candidates(X, y, "classification")

    assert result["best_candidate"] is not None
    assert len(result["candidates"]) > 0

    saved_path = result["best_candidate"]["model_path"]
    loaded_model = joblib.load(saved_path)

    predictions = loaded_model.predict(
        pd.DataFrame({
            "age": [31, 41],
            "city": ["NEW_CITY", "A"]
        })
    )

    assert len(predictions) == 2


def test_regression_trainer_accepts_categorical_features(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)

    X = pd.DataFrame({
        "size": list(range(20, 40)),
        "location": ["North", "South"] * 10
    })
    y = pd.Series([value * 2.5 + 10 for value in range(20, 40)])

    trainer = CandidateTrainer(random_state=42)
    result = trainer.train_candidates(X, y, "regression")

    assert result["best_candidate"] is not None
    assert result["primary_metric"] == "rmse"


def test_trainer_rejects_single_class_classification():
    X = pd.DataFrame({"age": [20, 30, 40, 50, 60]})
    y = pd.Series([1, 1, 1, 1, 1])

    trainer = CandidateTrainer()

    try:
        trainer.train_candidates(X, y, "classification")
    except ValueError as error:
        assert "two target classes" in str(error)
    else:
        raise AssertionError("Expected single-class data to be rejected.")
