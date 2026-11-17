from __future__ import annotations

import json
from typing import Any


def _normalise(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "value"):
        value = value.value
    return str(value).strip().upper()


def _as_mapping(value: Any) -> dict:
    if isinstance(value, dict):
        return value
    if hasattr(value, "keys"):
        try:
            return dict(value)
        except Exception:
            return {}
    return {}


def _payload(run: Any) -> dict:
    data = _as_mapping(run)
    for key in ("payload_json", "result_json", "payload", "result"):
        value = data.get(key)
        if isinstance(value, str):
            try:
                decoded = json.loads(value)
                if isinstance(decoded, dict):
                    data["_decoded_payload"] = decoded
            except (ValueError, TypeError):
                pass
        elif isinstance(value, dict):
            data["_decoded_payload"] = value
    return data


def _walk(value: Any, depth: int = 0):
    if depth > 12:
        return
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key).lower(), item
            yield from _walk(item, depth + 1)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk(item, depth + 1)


def _find(data: dict, names: tuple[str, ...]):
    wanted = {name.lower() for name in names}

    for key in wanted:
        if key in data and data[key] is not None:
            return data[key]

    for key, value in _walk(data):
        if key in wanted and value is not None:
            return value

    return None


def _number(value):
    try:
        number = float(value)
        if number != number or abs(number) == float("inf"):
            return None
        return number
    except (TypeError, ValueError):
        return None


def extract_run_facts(run: Any) -> dict:
    """Extract monitoring facts from a persisted run or nested result."""
    data = _payload(run)
    decoded = data.get("_decoded_payload")
    if isinstance(decoded, dict):
        data = {**data, **decoded}

    state = _normalise(_find(
        data, ("state", "model_state", "health_state", "status")
    ))
    action = _normalise(_find(
        data, ("action", "recommended_action", "recommendation")
    ))
    task_type = _normalise(_find(data, ("task_type", "problem_type")))
    performance_drop = _number(_find(
        data, ("performance_drop", "performance_degradation", "metric_drop")
    ))
    drift_value = _find(
        data, ("drift_detected", "is_drifted", "has_drift")
    )

    drifted = None
    if isinstance(drift_value, bool):
        drifted = drift_value
    elif drift_value is not None:
        drifted = _normalise(drift_value) in {
            "TRUE", "YES", "DRIFTED", "DETECTED"
        }

    run_id = _find(data, ("run_id", "id"))
    timestamp = _find(
        data, ("created_at", "timestamp", "training_timestamp", "run_timestamp")
    )
    metric_name = _find(data, ("metric_name", "primary_metric"))
    metric_value = _number(_find(data, ("metric_value", "primary_metric_value")))

    return {
        "run_id": str(run_id) if run_id is not None else "unknown",
        "timestamp": str(timestamp) if timestamp is not None else "",
        "state": state or "UNKNOWN",
        "action": action or "UNKNOWN",
        "task_type": task_type or "UNKNOWN",
        "performance_drop": performance_drop,
        "drift_detected": drifted,
        "metric_name": str(metric_name) if metric_name is not None else "",
        "metric_value": metric_value,
    }


def generate_alerts(
    run: Any,
    performance_drop_threshold: float = 0.05,
) -> list[dict]:
    """Generate deterministic alerts from one persisted monitoring run."""
    if performance_drop_threshold < 0:
        raise ValueError("performance_drop_threshold cannot be negative.")

    facts = extract_run_facts(run)
    alerts = []

    def add(severity, code, title, message):
        alerts.append({
            "severity": severity,
            "code": code,
            "title": title,
            "message": message,
            "run_id": facts["run_id"],
            "timestamp": facts["timestamp"],
        })

    if facts["state"] == "DATA_QUALITY_ISSUE":
        add(
            "CRITICAL", "DATA_QUALITY",
            "Data quality issue",
            "The decision engine identified a data-quality issue. Investigate the input data before trusting predictions.",
        )
    elif facts["state"] == "DEGRADED":
        add(
            "CRITICAL", "MODEL_DEGRADED",
            "Model health degraded",
            "The model is in a DEGRADED state. Review performance and consider the recommended retraining action.",
        )
    elif facts["state"] == "INVESTIGATING":
        add(
            "WARNING", "MODEL_INVESTIGATING",
            "Model requires investigation",
            "The model is under investigation. Review drift and performance evidence.",
        )

    if facts["action"] == "TRIGGER_RETRAIN":
        add(
            "WARNING", "RETRAIN_RECOMMENDED",
            "Retraining recommended",
            "The decision engine recommends triggering model retraining.",
        )
    elif facts["action"] == "INVESTIGATE_DATA":
        add(
            "WARNING", "INVESTIGATE_DATA",
            "Investigate incoming data",
            "The decision engine recommends investigating incoming data quality.",
        )

    drop = facts["performance_drop"]
    if drop is not None and drop >= performance_drop_threshold:
        add(
            "WARNING", "PERFORMANCE_DROP",
            "Performance drop threshold exceeded",
            f"Recorded performance drop is {drop:.4f}; configured threshold is {performance_drop_threshold:.4f}.",
        )

    if facts["drift_detected"] is True:
        add(
            "INFO", "DRIFT_DETECTED",
            "Feature drift detected",
            "The monitoring record indicates that feature drift was detected. Check whether it is associated with performance loss.",
        )

    return alerts


def evaluate_run_health(
    run: Any,
    performance_drop_threshold: float = 0.05,
) -> dict:
    """Calculate a transparent heuristic health score from 0 to 100."""
    facts = extract_run_facts(run)
    alerts = generate_alerts(run, performance_drop_threshold)
    score = 100.0

    state_penalties = {
        "HEALTHY": 0,
        "INVESTIGATING": 15,
        "DEGRADED": 45,
        "DATA_QUALITY_ISSUE": 55,
        "UNKNOWN": 10,
    }
    score -= state_penalties.get(facts["state"], 10)

    if facts["action"] == "TRIGGER_RETRAIN":
        score -= 15
    elif facts["action"] == "INVESTIGATE_DATA":
        score -= 15
    elif facts["action"] == "MONITOR_CLOSELY":
        score -= 5

    drop = facts["performance_drop"]
    if drop is not None and drop > 0:
        score -= min(25.0, drop * 100.0)

    if facts["drift_detected"] is True:
        score -= 10

    score = max(0.0, min(100.0, score))

    if score >= 85:
        label = "HEALTHY"
    elif score >= 65:
        label = "WATCH"
    elif score >= 40:
        label = "AT RISK"
    else:
        label = "CRITICAL"

    return {
        **facts,
        "health_score": round(score, 2),
        "health_label": label,
        "alert_count": len(alerts),
        "alerts": alerts,
    }


def generate_history_alerts(
    runs: list,
    performance_drop_threshold: float = 0.05,
) -> list[dict]:
    """Generate alerts for a collection of stored monitoring runs."""
    output = []
    for run in runs:
        output.extend(generate_alerts(run, performance_drop_threshold))
    return output
