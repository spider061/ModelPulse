import pandas as pd
import pytest

import app.training.retraining as retraining


class FakeTrainer:
    def __init__(self, result):
        self.result = result
        self.called = False

    def train_candidates(self, X, y, task_type):
        self.called = True
        return self.result


def make_candidate(tmp_path, name, metric):
    artifact = tmp_path / f"{name}.joblib"
    artifact.write_bytes(b"test-model")
    return {
        "model_name": name,
        "model_path": str(artifact),
        "metrics": {"f1": metric, "rmse": metric},
    }


def make_data(rows=50):
    X = pd.DataFrame({"feature": range(rows)})
    y = pd.Series([index % 2 for index in range(rows)])
    return X, y


def test_retraining_skips_when_not_recommended(tmp_path):
    X, y = make_data()
    trainer = FakeTrainer({})

    result = retraining.run_evidence_based_retraining(
        {"recommended_action": "MONITOR_CLOSELY"},
        X, y, "classification", trainer,
    )

    assert result["status"] == "SKIPPED"
    assert trainer.called is False


def test_retraining_rejects_insufficient_data():
    X, y = make_data(10)
    trainer = FakeTrainer({})

    with pytest.raises(ValueError, match="Insufficient"):
        retraining.run_evidence_based_retraining(
            {"action": "TRIGGER_RETRAIN"},
            X, y, "classification", trainer,
            min_samples=40,
        )


def test_retraining_requires_matching_feature_and_label_rows():
    X, y = make_data(50)
    trainer = FakeTrainer({})

    with pytest.raises(ValueError, match="same number"):
        retraining.run_evidence_based_retraining(
            {"action": "TRIGGER_RETRAIN"},
            X, y.iloc[:-1], "classification", trainer,
        )


def test_invalid_task_type_is_rejected():
    X, y = make_data()
    trainer = FakeTrainer({})

    with pytest.raises(ValueError, match="task_type"):
        retraining.run_evidence_based_retraining(
            {"action": "TRIGGER_RETRAIN"},
            X, y, "clustering", trainer,
        )


def test_candidates_are_registered_without_automatic_promotion(
    tmp_path, monkeypatch
):
    X, y = make_data()
    first = make_candidate(tmp_path, "random_forest", 0.91)
    second = make_candidate(tmp_path, "decision_tree", 0.82)

    trainer = FakeTrainer({
        "primary_metric": "f1",
        "candidates": [second, first],
    })

    registrations = []

    def fake_register_model(**kwargs):
        registrations.append(kwargs)
        return f"model-{len(registrations)}"

    monkeypatch.setattr(retraining, "register_model", fake_register_model)

    result = retraining.run_evidence_based_retraining(
        {"action": "TRIGGER_RETRAIN"},
        X, y, "classification", trainer,
        db_path=tmp_path / "registry.db",
    )

    assert result["status"] == "COMPLETED"
    assert len(registrations) == 2
    assert result["best_candidate"]["model_name"] == "random_forest"
    assert result["promoted_model"] is None


def test_lower_is_better_metric_selects_lowest_candidate(
    tmp_path, monkeypatch
):
    X, y = make_data()
    worse = make_candidate(tmp_path, "worse", 0.8)
    better = make_candidate(tmp_path, "better", 0.2)

    trainer = FakeTrainer({
        "primary_metric": "rmse",
        "candidates": [worse, better],
    })

    monkeypatch.setattr(
        retraining,
        "register_model",
        lambda **kwargs: kwargs["model_name"],
    )

    result = retraining.run_evidence_based_retraining(
        {"action": "TRIGGER_RETRAIN"},
        X, y, "regression", trainer,
    )

    assert result["metric_direction"] == "lower"
    assert result["best_candidate"]["model_name"] == "better"


def test_promotion_requires_explicit_approval(
    tmp_path, monkeypatch
):
    X, y = make_data()
    candidate = make_candidate(tmp_path, "candidate", 0.9)
    trainer = FakeTrainer({
        "primary_metric": "f1",
        "candidates": [candidate],
    })

    promoted = []
    monkeypatch.setattr(
        retraining, "register_model",
        lambda **kwargs: "candidate-id",
    )
    monkeypatch.setattr(
        retraining, "get_champion",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        retraining, "promote_model",
        lambda *args, **kwargs: promoted.append(args[0]),
    )

    result = retraining.run_evidence_based_retraining(
        {"action": "TRIGGER_RETRAIN"},
        X, y, "classification", trainer,
        approve_promotion=False,
    )

    assert result["promoted_model"] is None
    assert promoted == []


def test_approved_candidate_can_be_promoted_when_no_champion(
    tmp_path, monkeypatch
):
    X, y = make_data()
    candidate = make_candidate(tmp_path, "candidate", 0.9)
    trainer = FakeTrainer({
        "primary_metric": "f1",
        "candidates": [candidate],
    })

    promoted = []
    monkeypatch.setattr(
        retraining, "register_model",
        lambda **kwargs: "candidate-id",
    )
    monkeypatch.setattr(
        retraining, "get_champion",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        retraining, "promote_model",
        lambda *args, **kwargs: promoted.append(args[0]),
    )

    result = retraining.run_evidence_based_retraining(
        {"action": "TRIGGER_RETRAIN"},
        X, y, "classification", trainer,
        approve_promotion=True,
    )

    assert result["promoted_model"] is not None
    assert promoted == ["candidate-id"]


def test_worse_challenger_cannot_replace_champion(
    tmp_path, monkeypatch
):
    X, y = make_data()
    candidate = make_candidate(tmp_path, "candidate", 0.80)
    trainer = FakeTrainer({
        "primary_metric": "f1",
        "candidates": [candidate],
    })

    promoted = []
    monkeypatch.setattr(
        retraining, "register_model",
        lambda **kwargs: "candidate-id",
    )
    monkeypatch.setattr(
        retraining, "get_champion",
        lambda *args, **kwargs: {
            "metric_name": "f1",
            "metric_value": 0.90,
        },
    )
    monkeypatch.setattr(
        retraining, "promote_model",
        lambda *args, **kwargs: promoted.append(args[0]),
    )

    result = retraining.run_evidence_based_retraining(
        {"action": "TRIGGER_RETRAIN"},
        X, y, "classification", trainer,
        approve_promotion=True,
    )

    assert result["promoted_model"] is None
    assert promoted == []
    assert "did not match or improve" in result["promotion_reason"]


def test_missing_candidate_artifacts_are_not_registered(monkeypatch):
    X, y = make_data()
    trainer = FakeTrainer({
        "primary_metric": "f1",
        "candidates": [{
            "model_name": "missing",
            "model_path": "missing-model.joblib",
            "metrics": {"f1": 0.9},
        }],
    })

    calls = []
    monkeypatch.setattr(
        retraining, "register_model",
        lambda **kwargs: calls.append(kwargs),
    )

    result = retraining.run_evidence_based_retraining(
        {"action": "TRIGGER_RETRAIN"},
        X, y, "classification", trainer,
    )

    assert result["status"] == "NO_VALID_CANDIDATES"
    assert calls == []
