import pytest

from app.decision_engine.engine import (
    DecisionEngine,
    ModelState,
    RecommendedAction,
)


@pytest.fixture
def engine():
    return DecisionEngine(performance_drop_threshold=0.05)


def test_healthy_model_without_drift(engine):
    state, action, reason = engine.evaluate(
        {"overall_drift_detected": False},
        ModelState.HEALTHY,
        0.0,
    )

    assert state == ModelState.HEALTHY
    assert action == RecommendedAction.NONE
    assert reason


def test_harmless_drift_does_not_trigger_retraining(engine):
    state, action, _ = engine.evaluate(
        {"overall_drift_detected": True},
        ModelState.HEALTHY,
        0.01,
    )

    assert state == ModelState.INVESTIGATING
    assert action == RecommendedAction.MONITOR_CLOSELY


def test_drift_with_significant_performance_drop_triggers_retraining(engine):
    state, action, _ = engine.evaluate(
        {"overall_drift_detected": True},
        ModelState.HEALTHY,
        0.15,
    )

    assert state == ModelState.DEGRADED
    assert action == RecommendedAction.TRIGGER_RETRAIN


def test_investigation_confirms_performance_drop(engine):
    state, action, _ = engine.evaluate(
        {"overall_drift_detected": False},
        ModelState.INVESTIGATING,
        0.10,
    )

    assert state == ModelState.DEGRADED
    assert action == RecommendedAction.TRIGGER_RETRAIN


def test_stable_investigation_returns_to_healthy(engine):
    state, action, _ = engine.evaluate(
        {"overall_drift_detected": False},
        ModelState.INVESTIGATING,
        0.01,
    )

    assert state == ModelState.HEALTHY
    assert action == RecommendedAction.NONE


def test_schema_errors_trigger_data_investigation_not_retraining(engine):
    report = {
        "overall_drift_detected": False,
        "schema_errors": ["feature_a is missing"],
    }

    state, action, _ = engine.evaluate(
        report,
        ModelState.HEALTHY,
        0.0,
    )

    assert state == ModelState.DATA_QUALITY_ISSUE
    assert action == RecommendedAction.INVESTIGATE_DATA


def test_missing_features_trigger_data_investigation(engine):
    report = {
        "overall_drift_detected": False,
        "missing_features": ["feature_a"],
    }

    state, action, _ = engine.evaluate(
        report,
        ModelState.HEALTHY,
        0.0,
    )

    assert state == ModelState.DATA_QUALITY_ISSUE
    assert action == RecommendedAction.INVESTIGATE_DATA


def test_invalid_feature_detail_triggers_data_investigation(engine):
    report = {
        "overall_drift_detected": False,
        "feature_details": {
            "age": {"status": "ERROR", "message": "Infinite values"}
        },
    }

    state, action, _ = engine.evaluate(
        report,
        ModelState.HEALTHY,
        0.0,
    )

    assert state == ModelState.DATA_QUALITY_ISSUE
    assert action == RecommendedAction.INVESTIGATE_DATA


def test_insufficient_samples_trigger_data_investigation(engine):
    report = {
        "overall_drift_detected": False,
        "feature_details": {
            "age": {"status": "INSUFFICIENT_DATA"}
        },
    }

    state, action, _ = engine.evaluate(
        report,
        ModelState.HEALTHY,
        0.0,
    )

    assert state == ModelState.DATA_QUALITY_ISSUE
    assert action == RecommendedAction.INVESTIGATE_DATA


def test_extra_features_alone_do_not_trigger_data_quality_issue(engine):
    report = {
        "overall_drift_detected": False,
        "extra_features": ["additional_column"],
    }

    state, action, _ = engine.evaluate(
        report,
        ModelState.HEALTHY,
        0.0,
    )

    assert state == ModelState.HEALTHY
    assert action == RecommendedAction.NONE


def test_recovered_data_quality_with_stable_performance(engine):
    state, action, _ = engine.evaluate(
        {"overall_drift_detected": False},
        ModelState.DATA_QUALITY_ISSUE,
        0.01,
    )

    assert state == ModelState.HEALTHY
    assert action == RecommendedAction.NONE


def test_recovered_data_quality_with_degradation(engine):
    state, action, _ = engine.evaluate(
        {"overall_drift_detected": False},
        ModelState.DATA_QUALITY_ISSUE,
        0.12,
    )

    assert state == ModelState.DEGRADED
    assert action == RecommendedAction.TRIGGER_RETRAIN


def test_degraded_model_continues_retraining(engine):
    state, action, _ = engine.evaluate(
        {"overall_drift_detected": False},
        ModelState.DEGRADED,
        0.0,
    )

    assert state == ModelState.DEGRADED
    assert action == RecommendedAction.TRIGGER_RETRAIN


def test_invalid_threshold_is_rejected():
    with pytest.raises(ValueError):
        DecisionEngine(performance_drop_threshold=-0.1)

    with pytest.raises(ValueError):
        DecisionEngine(performance_drop_threshold=1.5)


def test_non_finite_performance_drop_is_rejected(engine):
    with pytest.raises(ValueError):
        engine.evaluate(
            {"overall_drift_detected": False},
            ModelState.HEALTHY,
            float("nan"),
        )


def test_invalid_report_is_rejected(engine):
    with pytest.raises(TypeError):
        engine.evaluate(
            [],
            ModelState.HEALTHY,
            0.0,
        )
