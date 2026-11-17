import numpy as np
import pandas as pd

from app.evaluation.evaluator import ModelEvaluator


class FixedPredictionModel:
    def __init__(self, predictions):
        self.predictions = np.asarray(predictions)

    def predict(self, X):
        return self.predictions


def test_binary_string_labels():
    X = pd.DataFrame({"feature": [1, 2, 3, 4]})
    y = pd.Series(["No", "Yes", "Yes", "No"])
    model = FixedPredictionModel(["No", "Yes", "No", "No"])

    result = ModelEvaluator().evaluate(
        model, X, y, task_type="classification"
    )

    assert "error" not in result
    assert "metrics" in result
    assert result["metrics"]["accuracy"] == 0.75
    assert result["metrics"]["f1_score"] == 0.6667


def test_binary_pass_fail_labels():
    X = pd.DataFrame({"feature": [1, 2, 3, 4]})
    y = pd.Series(["Fail", "Pass", "Pass", "Fail"])
    model = FixedPredictionModel(["Fail", "Pass", "Pass", "Fail"])

    result = ModelEvaluator().evaluate(
        model, X, y, task_type="classification"
    )

    assert "error" not in result
    assert result["metrics"]["accuracy"] == 1.0
    assert result["metrics"]["f1_score"] == 1.0


def test_evaluator_keeps_existing_result_contract():
    X = pd.DataFrame({"feature": [1, 2, 3, 4]})
    y = pd.Series([0, 1, 1, 0])
    model = FixedPredictionModel([0, 1, 0, 0])

    result = ModelEvaluator().evaluate(
        model, X, y, task_type="classification"
    )

    assert result["task_type"] == "classification"
    assert result["num_samples"] == 4
    assert isinstance(result["metrics"], dict)
    assert "f1_score" in result["metrics"]