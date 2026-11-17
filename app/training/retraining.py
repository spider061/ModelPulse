"""Evidence-based retraining and safe candidate promotion."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import math
import uuid

import pandas as pd

from app.registry.model_registry import (
    get_champion,
    promote_model,
    register_model,
)


LOWER_IS_BETTER = {
    "rmse",
    "mse",
    "mae",
    "log_loss",
    "loss",
    "error",
}


def _value(source: Any, *names: str) -> Any:
    """Read a value from a dictionary or an object."""
    for name in names:
        if isinstance(source, dict) and name in source:
            return source[name]
        if hasattr(source, name):
            return getattr(source, name)
    return None


def _action_name(decision: Any) -> str:
    """Normalize a decision-engine action."""
    action = _value(
        decision,
        "recommended_action",
        "action",
        "recommendation",
    )

    if action is None:
        return ""

    return str(getattr(action, "value", action)).strip().upper()


def _metric_direction(metric_name: str) -> str:
    name = str(metric_name).strip().lower()
    return "lower" if name in LOWER_IS_BETTER else "higher"


def _finite_number(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _candidate_name(candidate: dict, index: int) -> str:
    name = (
        candidate.get("model_name")
        or candidate.get("name")
        or candidate.get("estimator_name")
    )

    if name:
        return str(name)

    path = candidate.get("model_path")
    if path:
        return Path(path).stem

    return f"Candidate_{index + 1}"


def run_evidence_based_retraining(
    decision: Any,
    X: pd.DataFrame,
    y: Any,
    task_type: str,
    trainer: Any,
    *,
    approve_promotion: bool = False,
    min_samples: int = 40,
    db_path: str | Path | None = None,
) -> dict:
    """
    Train and register challengers only when retraining is recommended.

    Promotion is never performed without explicit approval. If a champion
    exists, the challenger must not have a worse comparable primary metric.
    """

    if _action_name(decision) != "TRIGGER_RETRAIN":
        return {
            "status": "SKIPPED",
            "reason": "The decision engine did not recommend retraining.",
            "registered_models": [],
            "promoted_model": None,
        }

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if X.empty or X.shape[1] == 0:
        raise ValueError("Training features must not be empty.")

    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows.")

    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 2:
        raise ValueError("min_samples must be an integer of at least 2.")

    if len(X) < min_samples:
        raise ValueError(
            f"Insufficient labeled data: {len(X)} rows; "
            f"at least {min_samples} are required."
        )

    task_type = str(task_type).strip().lower()
    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be classification or regression.")

    if not hasattr(trainer, "train_candidates"):
        raise TypeError("trainer must provide train_candidates().")

    training_result = trainer.train_candidates(
        X,
        y,
        task_type=task_type,
    )

    if not isinstance(training_result, dict):
        raise TypeError("Trainer must return a dictionary.")

    candidates = training_result.get("candidates")

    # CandidateTrainer returns a dictionary keyed by model name.
    # Normalize it while retaining compatibility with list-based trainers.
    if isinstance(candidates, dict):
        normalized_candidates = []
        for candidate_name, candidate_data in candidates.items():
            if isinstance(candidate_data, dict):
                candidate_data = dict(candidate_data)
                candidate_data.setdefault("model_name", candidate_name)
            normalized_candidates.append(candidate_data)
        candidates = normalized_candidates
    if not isinstance(candidates, list) or not candidates:
        return {
            "status": "NO_CANDIDATES",
            "reason": "Training produced no candidate models.",
            "registered_models": [],
            "promoted_model": None,
            "training_result": training_result,
        }

    metric_name = training_result.get("primary_metric")
    if not metric_name:
        raise ValueError("Training result does not specify primary_metric.")

    valid_candidates = []

    for index, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            continue

        artifact = candidate.get("model_path")
        metrics = candidate.get("metrics")

        if not artifact or not Path(artifact).is_file():
            continue

        if not isinstance(metrics, dict):
            continue

        metric_value = metrics.get(metric_name)
        if not _finite_number(metric_value):
            continue

        valid_candidates.append({
            "index": index,
            "candidate": candidate,
            "model_name": _candidate_name(candidate, index),
            "artifact": str(Path(artifact).resolve()),
            "metric_value": float(metric_value),
        })

    if not valid_candidates:
        return {
            "status": "NO_VALID_CANDIDATES",
            "reason": "No candidate had an existing artifact and a finite primary metric.",
            "registered_models": [],
            "promoted_model": None,
        }

    direction = _metric_direction(metric_name)

    valid_candidates.sort(
        key=lambda item: item["metric_value"],
        reverse=(direction == "higher"),
    )

    registered = []
    best_registered = None
    registration_errors = []

    for item in valid_candidates:
        candidate = item["candidate"]
        version = (
            datetime.now(timezone.utc).strftime("v%Y%m%d%H%M%S")
            + "_"
            + uuid.uuid4().hex[:8]
        )

        try:
            model_id = register_model(
                model_name=item["model_name"],
                version=version,
                artifact_path=item["artifact"],
                task_type=task_type,
                metric_name=metric_name,
                metric_value=item["metric_value"],
                notes="Evidence-based retraining candidate",
                db_path=db_path,
            )

            if isinstance(model_id, dict):
                model_id = model_id.get("model_id") or model_id.get("id")

            if model_id is None:
                raise RuntimeError("Registry did not return a model ID.")

            entry = {
                "model_id": model_id,
                "model_name": item["model_name"],
                "version": version,
                "metric_name": metric_name,
                "metric_value": item["metric_value"],
                "artifact_path": item["artifact"],
            }

            registered.append(entry)

            if best_registered is None:
                best_registered = entry

        except Exception as exc:
            registration_errors.append({
                "model_name": item["model_name"],
                "error": str(exc),
            })

    if not registered:
        return {
            "status": "REGISTRATION_FAILED",
            "reason": "No candidate could be registered.",
            "registered_models": [],
            "registration_errors": registration_errors,
            "promoted_model": None,
        }

    promoted = None
    promotion_reason = "Promotion requires explicit approval."

    if approve_promotion and best_registered is not None:
        champion = get_champion(task_type, db_path=db_path)

        safe_to_promote = True

        if champion:
            champion_metric_name = champion.get("metric_name")
            champion_metric_value = champion.get("metric_value")

            if (
                champion_metric_name != metric_name
                or not _finite_number(champion_metric_value)
            ):
                safe_to_promote = False
                promotion_reason = (
                    "Existing champion has no comparable valid primary metric. "
                    "Manual review is required."
                )
            else:
                champion_value = float(champion_metric_value)
                challenger_value = best_registered["metric_value"]

                if direction == "higher":
                    safe_to_promote = challenger_value >= champion_value
                else:
                    safe_to_promote = challenger_value <= champion_value

                if not safe_to_promote:
                    promotion_reason = (
                        "Best challenger did not match or improve the champion's "
                        "primary metric. Champion retained."
                    )

        if safe_to_promote:
            promote_model(
                best_registered["model_id"],
                db_path=db_path,
            )
            promoted = best_registered
            promotion_reason = "Approved candidate passed the metric gate."

    return {
        "status": "COMPLETED",
        "task_type": task_type,
        "primary_metric": metric_name,
        "metric_direction": direction,
        "registered_models": registered,
        "registration_errors": registration_errors,
        "best_candidate": best_registered,
        "promoted_model": promoted,
        "promotion_reason": promotion_reason,
        "training_timestamp": training_result.get("training_timestamp"),
    }
