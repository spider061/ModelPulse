from __future__ import annotations

import pandas as pd

from app.monitoring.alerts import evaluate_run_health


def build_health_history(
    runs: list,
    performance_drop_threshold: float = 0.05,
) -> pd.DataFrame:
    """Convert stored monitoring runs into a dashboard-friendly table."""
    rows = []

    for run in runs:
        item = evaluate_run_health(run, performance_drop_threshold)
        rows.append({
            "run_id": item["run_id"],
            "timestamp": item["timestamp"],
            "state": item["state"],
            "action": item["action"],
            "task_type": item["task_type"],
            "health_score": item["health_score"],
            "health_label": item["health_label"],
            "alert_count": item["alert_count"],
            "performance_drop": item["performance_drop"],
            "drift_detected": item["drift_detected"],
            "metric_name": item["metric_name"],
            "metric_value": item["metric_value"],
        })

    return pd.DataFrame(rows)
