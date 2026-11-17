from pathlib import Path

import pytest

from app.persistence.store import (
    get_recent_runs,
    get_run_count,
    save_analysis_run,
)
from app.registry.model_registry import (
    get_champion,
    get_model,
    list_models,
    promote_model,
    register_model,
    rollback_champion,
)


def test_monitoring_run_is_saved(tmp_path):
    db = tmp_path / "test.db"

    run_id = save_analysis_run(
        {
            "task_type": "classification",
            "state": "INVESTIGATING",
            "action": "MONITOR_CLOSELY",
            "performance_drop": 0.01,
            "overall_drift_detected": True,
        },
        dataset_name="test.csv",
        db_path=db,
    )

    runs = get_recent_runs(db_path=db)

    assert len(runs) == 1
    assert runs[0]["run_id"] == run_id
    assert runs[0]["dataset_name"] == "test.csv"
    assert runs[0]["task_type"] == "classification"
    assert runs[0]["model_state"] == "INVESTIGATING"
    assert runs[0]["recommended_action"] == "MONITOR_CLOSELY"
    assert runs[0]["drift_detected"] == 1
    assert get_run_count(db_path=db) == 1


def test_monitoring_history_preserves_multiple_runs(tmp_path):
    db = tmp_path / "test.db"

    save_analysis_run({"task_type": "regression"}, "a.csv", db)
    save_analysis_run({"task_type": "classification"}, "b.csv", db)

    assert get_run_count(db_path=db) == 2


def test_monitoring_rejects_non_dictionary_result(tmp_path):
    with pytest.raises(TypeError):
        save_analysis_run("invalid", db_path=tmp_path / "test.db")


def test_register_model_creates_candidate(tmp_path):
    db = tmp_path / "test.db"
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"test artifact")

    model_id = register_model(
        "RandomForest",
        "v1",
        artifact,
        "classification",
        db_path=db,
    )

    model = get_model(model_id, db_path=db)

    assert model["status"] == "CANDIDATE"
    assert model["version"] == "v1"
    assert Path(model["artifact_path"]).is_file()


def test_registry_rejects_missing_artifact(tmp_path):
    with pytest.raises(FileNotFoundError):
        register_model(
            "Model",
            "v1",
            tmp_path / "missing.joblib",
            "classification",
            db_path=tmp_path / "test.db",
        )


def test_registry_rejects_invalid_task(tmp_path):
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"test")

    with pytest.raises(ValueError):
        register_model(
            "Model",
            "v1",
            artifact,
            "clustering",
            db_path=tmp_path / "test.db",
        )


def test_model_promotion_and_rollback(tmp_path):
    db = tmp_path / "test.db"
    artifact_a = tmp_path / "a.joblib"
    artifact_b = tmp_path / "b.joblib"
    artifact_a.write_bytes(b"model a")
    artifact_b.write_bytes(b"model b")

    model_a = register_model(
        "RandomForest", "v1", artifact_a, "classification", db_path=db
    )
    model_b = register_model(
        "RandomForest", "v2", artifact_b, "classification", db_path=db
    )

    promote_model(model_a, db_path=db)
    assert get_champion("classification", db_path=db)["model_id"] == model_a

    promote_model(model_b, db_path=db)
    assert get_champion("classification", db_path=db)["model_id"] == model_b

    assert get_model(model_a, db_path=db)["status"] == "ARCHIVED"

    restored = rollback_champion("classification", db_path=db)

    assert restored["model_id"] == model_a
    assert get_model(model_b, db_path=db)["status"] == "ARCHIVED"


def test_registry_rejects_duplicate_champion_promotion(tmp_path):
    db = tmp_path / "test.db"
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"model")

    model_id = register_model(
        "Model", "v1", artifact, "regression", db_path=db
    )

    promote_model(model_id, db_path=db)

    with pytest.raises(ValueError):
        promote_model(model_id, db_path=db)


def test_rollback_without_promotion_fails(tmp_path):
    db = tmp_path / "test.db"

    with pytest.raises(ValueError):
        rollback_champion("classification", db_path=db)


def test_registry_lists_models_by_status(tmp_path):
    db = tmp_path / "test.db"
    artifact = tmp_path / "model.joblib"
    artifact.write_bytes(b"model")

    register_model(
        "Model", "v1", artifact, "regression", db_path=db
    )

    assert len(list_models(status="CANDIDATE", db_path=db)) == 1
    assert len(list_models(status="CHAMPION", db_path=db)) == 0


def test_database_connection_is_closed_after_context(tmp_path):
    import sqlite3
    import pytest
    from app.persistence.store import _connect

    database = tmp_path / "connection_lifecycle.db"

    with _connect(database) as connection:
        assert connection.execute("SELECT 1").fetchone()[0] == 1

    with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
        connection.execute("SELECT 1")
