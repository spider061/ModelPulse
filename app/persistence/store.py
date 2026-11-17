"""SQLite persistence for Model Pulse monitoring history."""

import json
import math
import sqlite3
from contextlib import contextmanager
import uuid
from datetime import date, datetime
from enum import Enum
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "model_pulse.db"


@contextmanager
def _connect(db_path=None):
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(path), timeout=30)

    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 30000")
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def initialize_database(db_path=None):
    """Create the monitoring and registry tables if needed."""

    with _connect(db_path) as connection:
        connection.execute("PRAGMA journal_mode = WAL")

        connection.execute("""
            CREATE TABLE IF NOT EXISTS monitoring_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                dataset_name TEXT,
                task_type TEXT,
                model_state TEXT,
                recommended_action TEXT,
                performance_drop REAL,
                drift_detected INTEGER,
                primary_metric TEXT,
                metric_value REAL,
                payload_json TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_monitoring_created
            ON monitoring_runs(created_at DESC)
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS registry_models (
                model_id TEXT PRIMARY KEY,
                model_name TEXT NOT NULL,
                version TEXT NOT NULL,
                artifact_path TEXT NOT NULL,
                task_type TEXT NOT NULL,
                metric_name TEXT,
                metric_value REAL,
                status TEXT NOT NULL
                    CHECK(status IN ('CANDIDATE', 'CHAMPION', 'ARCHIVED')),
                created_at TEXT NOT NULL,
                notes TEXT,
                UNIQUE(model_name, version)
            )
        """)

        connection.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_one_champion_per_task
            ON registry_models(task_type)
            WHERE status = 'CHAMPION'
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS registry_events (
                event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL,
                model_id TEXT NOT NULL,
                previous_model_id TEXT,
                task_type TEXT NOT NULL,
                related_event_id INTEGER,
                created_at TEXT NOT NULL,
                FOREIGN KEY(model_id) REFERENCES registry_models(model_id)
            )
        """)

        connection.execute("""
            CREATE INDEX IF NOT EXISTS idx_registry_events
            ON registry_events(task_type, event_id DESC)
        """)


def _json_safe(value):
    """Convert common scientific Python objects into JSON-safe values."""

    if isinstance(value, Enum):
        return value.value

    if isinstance(value, (datetime, date)):
        return value.isoformat()

    if isinstance(value, Path):
        return str(value)

    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())

    if isinstance(value, np.generic):
        return _json_safe(value.item())

    if isinstance(value, pd.DataFrame):
        return _json_safe(value.to_dict(orient="records"))

    if isinstance(value, pd.Series):
        return _json_safe(value.to_dict())

    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if value is None or isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def _find_value(data, names):
    """Find the first matching field in a nested result dictionary."""

    if isinstance(data, dict):
        for key, value in data.items():
            if str(key).lower() in names:
                return value

        for value in data.values():
            found = _find_value(value, names)
            if found is not None:
                return found

    elif isinstance(data, (list, tuple)):
        for value in data:
            found = _find_value(value, names)
            if found is not None:
                return found

    return None


def save_analysis_run(result, dataset_name=None, db_path=None):
    """Persist one completed dashboard analysis."""

    if not isinstance(result, dict):
        raise TypeError("Analysis result must be a dictionary.")

    safe_result = _json_safe(result)
    payload = json.dumps(safe_result, allow_nan=False)

    state = _find_value(safe_result, {"state", "model_state", "current_state"})
    action = _find_value(
        safe_result,
        {"action", "recommended_action", "recommendation"}
    )
    task_type = _find_value(safe_result, {"task_type"})
    performance_drop = _find_value(
        safe_result,
        {"performance_drop"}
    )
    drift_detected = _find_value(
        safe_result,
        {"overall_drift_detected", "drift_detected"}
    )
    primary_metric = _find_value(
        safe_result,
        {"primary_metric", "metric_name"}
    )
    metric_value = _find_value(
        safe_result,
        {"metric_value", "primary_metric_value"}
    )

    def safe_float(value):
        try:
            number = float(value)
            return number if math.isfinite(number) else None
        except (TypeError, ValueError):
            return None

    run_id = str(uuid.uuid4())

    initialize_database(db_path)

    with _connect(db_path) as connection:
        connection.execute("""
            INSERT INTO monitoring_runs (
                run_id, created_at, dataset_name, task_type,
                model_state, recommended_action, performance_drop,
                drift_detected, primary_metric, metric_value, payload_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            run_id,
            datetime.now().astimezone().isoformat(),
            str(dataset_name) if dataset_name is not None else None,
            str(task_type) if task_type is not None else None,
            str(state) if state is not None else None,
            str(action) if action is not None else None,
            safe_float(performance_drop),
            int(bool(drift_detected)) if drift_detected is not None else None,
            str(primary_metric) if primary_metric is not None else None,
            safe_float(metric_value),
            payload
        ))

    return run_id


def get_recent_runs(limit=100, db_path=None):
    """Return recent monitoring runs, newest first."""

    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer.")

    initialize_database(db_path)

    with _connect(db_path) as connection:
        rows = connection.execute("""
            SELECT * FROM monitoring_runs
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return [dict(row) for row in rows]


def get_run_count(db_path=None):
    initialize_database(db_path)

    with _connect(db_path) as connection:
        return connection.execute(
            "SELECT COUNT(*) FROM monitoring_runs"
        ).fetchone()[0]


def delete_monitoring_run(run_id, db_path=None):
    """Delete a single history entry."""

    initialize_database(db_path)

    with _connect(db_path) as connection:
        cursor = connection.execute(
            "DELETE FROM monitoring_runs WHERE run_id = ?",
            (str(run_id),)
        )
        return cursor.rowcount > 0
