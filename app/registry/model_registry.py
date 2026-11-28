"""Versioned model registry with champion promotion and rollback."""

import sqlite3
import uuid
from datetime import datetime
from pathlib import Path

from app.persistence.store import (
    PROJECT_ROOT,
    _connect,
    initialize_database,
)


def register_model(
    model_name,
    version,
    artifact_path,
    task_type,
    metric_name=None,
    metric_value=None,
    notes=None,
    db_path=None
):
    """Register an existing model artifact as a candidate."""

    model_name = str(model_name).strip()
    version = str(version).strip()
    task_type = str(task_type).strip().lower()

    if not model_name or not version:
        raise ValueError("Model name and version are required.")

    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be classification or regression.")

    path = Path(artifact_path).expanduser().resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}")

    if path.suffix.lower() not in {".joblib", ".pkl"}:
        raise ValueError("Only .joblib and .pkl model artifacts are supported.")

    if metric_value is not None:
        metric_value = float(metric_value)

    initialize_database(db_path)
    model_id = str(uuid.uuid4())

    with _connect(db_path) as connection:
        connection.execute("""
            INSERT INTO registry_models (
                model_id, model_name, version, artifact_path,
                task_type, metric_name, metric_value,
                status, created_at, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'CANDIDATE', ?, ?)
        """, (
            model_id,
            model_name,
            version,
            str(path),
            task_type,
            metric_name,
            metric_value,
            datetime.now().astimezone().isoformat(),
            notes
        ))

    return model_id


def list_models(task_type=None, status=None, db_path=None):
    initialize_database(db_path)

    query = "SELECT * FROM registry_models WHERE 1=1"
    parameters = []

    if task_type:
        query += " AND task_type = ?"
        parameters.append(str(task_type).lower())

    if status:
        query += " AND status = ?"
        parameters.append(str(status).upper())

    query += " ORDER BY created_at DESC"

    with _connect(db_path) as connection:
        rows = connection.execute(query, parameters).fetchall()

    return [dict(row) for row in rows]


def get_model(model_id, db_path=None):
    initialize_database(db_path)

    with _connect(db_path) as connection:
        row = connection.execute(
            "SELECT * FROM registry_models WHERE model_id = ?",
            (str(model_id),)
        ).fetchone()

    return dict(row) if row else None


def get_champion(task_type, db_path=None):
    initialize_database(db_path)

    with _connect(db_path) as connection:
        row = connection.execute("""
            SELECT * FROM registry_models
            WHERE task_type = ? AND status = 'CHAMPION'
        """, (str(task_type).lower(),)).fetchone()

    return dict(row) if row else None


def promote_model(model_id, db_path=None):
    """Promote a candidate and archive the previous champion atomically."""

    initialize_database(db_path)

    with _connect(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")

        model = connection.execute("""
            SELECT * FROM registry_models WHERE model_id = ?
        """, (str(model_id),)).fetchone()

        if model is None:
            raise ValueError("Model does not exist in the registry.")

        if model["status"] == "CHAMPION":
            raise ValueError("This model is already the champion.")

        previous = connection.execute("""
            SELECT * FROM registry_models
            WHERE task_type = ? AND status = 'CHAMPION'
        """, (model["task_type"],)).fetchone()

        previous_id = previous["model_id"] if previous else None

        if previous_id:
            connection.execute("""
                UPDATE registry_models
                SET status = 'ARCHIVED'
                WHERE model_id = ?
            """, (previous_id,))

        connection.execute("""
            UPDATE registry_models
            SET status = 'CHAMPION'
            WHERE model_id = ?
        """, (model["model_id"],))

        connection.execute("""
            INSERT INTO registry_events (
                event_type, model_id, previous_model_id,
                task_type, created_at
            )
            VALUES ('PROMOTION', ?, ?, ?, ?)
        """, (
            model["model_id"],
            previous_id,
            model["task_type"],
            datetime.now().astimezone().isoformat()
        ))

    return get_model(model_id, db_path)


def rollback_champion(task_type, db_path=None):
    """Undo the latest unrolled-back promotion for a task."""

    initialize_database(db_path)
    task_type = str(task_type).lower()

    with _connect(db_path) as connection:
        connection.execute("BEGIN IMMEDIATE")

        promotion = connection.execute("""
            SELECT p.*
            FROM registry_events p
            WHERE p.event_type = 'PROMOTION'
              AND p.task_type = ?
              AND NOT EXISTS (
                  SELECT 1 FROM registry_events r
                  WHERE r.event_type = 'ROLLBACK'
                    AND r.related_event_id = p.event_id
              )
            ORDER BY p.event_id DESC
            LIMIT 1
        """, (task_type,)).fetchone()

        if promotion is None:
            raise ValueError("There is no promotion available to roll back.")

        promoted_id = promotion["model_id"]
        previous_id = promotion["previous_model_id"]

        current = connection.execute("""
            SELECT status FROM registry_models WHERE model_id = ?
        """, (promoted_id,)).fetchone()

        if current is None or current["status"] != "CHAMPION":
            raise ValueError(
                "The promoted model is no longer the active champion."
            )

        connection.execute("""
            UPDATE registry_models
            SET status = 'ARCHIVED'
            WHERE model_id = ?
        """, (promoted_id,))

        if previous_id:
            connection.execute("""
                UPDATE registry_models
                SET status = 'CHAMPION'
                WHERE model_id = ?
            """, (previous_id,))

        connection.execute("""
            INSERT INTO registry_events (
                event_type, model_id, previous_model_id,
                task_type, related_event_id, created_at
            )
            VALUES ('ROLLBACK', ?, ?, ?, ?, ?)
        """, (
            previous_id or promoted_id,
            promoted_id,
            task_type,
            promotion["event_id"],
            datetime.now().astimezone().isoformat()
        ))

    return get_champion(task_type, db_path)


def get_registry_events(limit=100, db_path=None):
    initialize_database(db_path)

    with _connect(db_path) as connection:
        rows = connection.execute("""
            SELECT * FROM registry_events
            ORDER BY event_id DESC LIMIT ?
        """, (int(limit),)).fetchall()

    return [dict(row) for row in rows]


def prune_unregistered_artifacts(db_path=None, dry_run=False):
    """Delete model files in data/models not referenced in registry_models."""
    initialize_database(db_path)
    models_dir = PROJECT_ROOT / "data" / "models"
    if not models_dir.exists():
        return []

    with _connect(db_path) as connection:
        rows = connection.execute("SELECT artifact_path FROM registry_models").fetchall()
        registered_paths = {Path(r["artifact_path"]).resolve() for r in rows if r["artifact_path"]}
        registered_names = {Path(r["artifact_path"]).name for r in rows if r["artifact_path"]}

    candidates = []
    for file_path in models_dir.glob("*"):
        if file_path.is_file() and file_path.suffix.lower() in {".joblib", ".pkl"}:
            if file_path.resolve() not in registered_paths and file_path.name not in registered_names:
                candidates.append(file_path)

    if not dry_run:
        for file_path in candidates:
            try:
                file_path.unlink(missing_ok=True)
            except Exception:
                pass

    return [str(p) for p in candidates]

