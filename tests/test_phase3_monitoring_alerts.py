import pandas as pd
import pytest

from app.monitoring.alerts import (
    extract_run_facts,
    generate_alerts,
    evaluate_run_health,
    generate_history_alerts,
)
from app.monitoring.health import build_health_history


def test_healthy_run_has_no_alerts():
    run = {
        "run_id": "r1",
        "state": "HEALTHY",
        "action": "NONE",
        "task_type": "classification",
    }
    assert generate_alerts(run) == []
    assert evaluate_run_health(run)["health_score"] == 100.0


def test_degraded_run_generates_critical_alert():
    run = {
        "run_id": "r2",
        "state": "DEGRADED",
        "action": "TRIGGER_RETRAIN",
    }
    alerts = generate_alerts(run)
    codes = {item["code"] for item in alerts}

    assert "MODEL_DEGRADED" in codes
    assert "RETRAIN_RECOMMENDED" in codes
    assert any(item["severity"] == "CRITICAL" for item in alerts)


def test_data_quality_issue_generates_critical_alert():
    alerts = generate_alerts({
        "run_id": "r3",
        "state": "DATA_QUALITY_ISSUE",
        "action": "INVESTIGATE_DATA",
    })
    assert any(item["code"] == "DATA_QUALITY" for item in alerts)


def test_performance_drop_threshold_is_applied():
    run = {
        "run_id": "r4",
        "state": "HEALTHY",
        "performance_drop": 0.08,
    }
    alerts = generate_alerts(run, performance_drop_threshold=0.05)
    assert any(item["code"] == "PERFORMANCE_DROP" for item in alerts)


def test_nested_json_payload_is_extracted():
    run = {
        "run_id": "r5",
        "payload_json": (
            '{"decision": {"state": "INVESTIGATING", '
            '"recommended_action": "MONITOR_CLOSELY"}}'
        ),
    }
    facts = extract_run_facts(run)
    assert facts["state"] == "INVESTIGATING"
    assert facts["action"] == "MONITOR_CLOSELY"


def test_drift_generates_information_alert():
    alerts = generate_alerts({
        "run_id": "r6",
        "state": "HEALTHY",
        "drift_detected": True,
    })
    assert any(item["code"] == "DRIFT_DETECTED" for item in alerts)


def test_health_score_is_bounded():
    result = evaluate_run_health({
        "run_id": "r7",
        "state": "DEGRADED",
        "action": "TRIGGER_RETRAIN",
        "performance_drop": 0.9,
        "drift_detected": True,
    })
    assert 0 <= result["health_score"] <= 100
    assert result["health_label"] == "CRITICAL"


def test_history_table_contains_expected_columns():
    history = build_health_history([
        {"run_id": "a", "state": "HEALTHY", "action": "NONE"},
        {"run_id": "b", "state": "DEGRADED", "action": "TRIGGER_RETRAIN"},
    ])
    assert len(history) == 2
    assert "health_score" in history.columns
    assert "alert_count" in history.columns


def test_history_alerts_aggregate_multiple_runs():
    alerts = generate_history_alerts([
        {"run_id": "a", "state": "DEGRADED"},
        {"run_id": "b", "state": "DATA_QUALITY_ISSUE"},
    ])
    assert len(alerts) >= 2


def test_negative_threshold_is_rejected():
    with pytest.raises(ValueError):
        generate_alerts({"state": "HEALTHY"}, -0.1)
