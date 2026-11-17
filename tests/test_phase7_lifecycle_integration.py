
from pathlib import Path

import pandas as pd

from app.training.retraining import run_evidence_based_retraining


class DictionaryCandidateTrainer:
    def __init__(self, artifact):
        self.artifact = artifact

    def train_candidates(self, X, y, task_type="classification"):
        return {
            "task_type": task_type,
            "primary_metric": "f1_score",
            "candidates": {
                "RandomForest": {
                    "model_path": str(self.artifact),
                    "metrics": {"f1_score": 0.86},
                }
            },
        }


def test_dictionary_candidates_are_registered(tmp_path):
    artifact = tmp_path / "candidate_random_forest.joblib"
    artifact.write_bytes(b"test-artifact")

    X = pd.DataFrame({
        "feature_a": range(50),
        "feature_b": [value % 5 for value in range(50)],
    })
    y = pd.Series([0, 1] * 25)

    result = run_evidence_based_retraining(
        decision={"action": "TRIGGER_RETRAIN"},
        X=X,
        y=y,
        task_type="classification",
        trainer=DictionaryCandidateTrainer(artifact),
        min_samples=40,
        db_path=tmp_path / "registry.db",
    )

    assert result["status"] == "COMPLETED"
    assert len(result["registered_models"]) == 1
    assert result["registered_models"][0]["model_name"] == "RandomForest"
    assert result["promoted_model"] is None


def test_retraining_does_not_run_without_recommendation(tmp_path):
    class MustNotRunTrainer:
        def train_candidates(self, *args, **kwargs):
            raise AssertionError("Trainer must not be called.")

    result = run_evidence_based_retraining(
        decision={"action": "MONITOR_CLOSELY"},
        X=pd.DataFrame({"feature": range(5)}),
        y=pd.Series([0, 1, 0, 1, 0]),
        task_type="classification",
        trainer=MustNotRunTrainer(),
        db_path=tmp_path / "registry.db",
    )

    assert result["status"] == "SKIPPED"


def test_dashboard_preserves_reference_target_data():
    source = Path("dashboard.py").read_text(encoding="utf-8-sig")

    assert '"y_reference": y_reference.copy()' in source
    assert '"target_col": target_col' in source


def test_lifecycle_page_exists():
    assert Path("pages/6_Model_Lifecycle_Control.py").is_file()
