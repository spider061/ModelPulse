from enum import Enum
from typing import Dict, Any, Tuple
import math


class ModelState(Enum):
    HEALTHY = "HEALTHY"
    INVESTIGATING = "INVESTIGATING"
    DEGRADED = "DEGRADED"
    DATA_QUALITY_ISSUE = "DATA_QUALITY_ISSUE"


class RecommendedAction(Enum):
    NONE = "NONE"
    MONITOR_CLOSELY = "MONITOR_CLOSELY"
    TRIGGER_RETRAIN = "TRIGGER_RETRAIN"
    INVESTIGATE_DATA = "INVESTIGATE_DATA"


class DecisionEngine:
    """
    Evidence-based decision engine for Model Pulse.

    Separates statistical drift, performance degradation,
    and incoming-data quality problems.
    """

    def __init__(self, performance_drop_threshold: float = 0.05):
        if (
            isinstance(performance_drop_threshold, bool)
            or not isinstance(performance_drop_threshold, (int, float))
            or not math.isfinite(performance_drop_threshold)
            or not 0 <= performance_drop_threshold <= 1
        ):
            raise ValueError(
                "performance_drop_threshold must be a finite number between 0 and 1."
            )

        self.performance_drop_threshold = float(performance_drop_threshold)

    @staticmethod
    def _has_data_quality_issue(drift_report: Dict[str, Any]) -> bool:
        """
        Detect invalid or insufficient incoming data.

        Extra features alone are not treated as errors because
        an adapter may safely ignore additional columns.
        """

        if drift_report.get("schema_errors"):
            return True

        if drift_report.get("missing_features"):
            return True

        feature_details = drift_report.get("feature_details", {})

        if isinstance(feature_details, dict):
            for detail in feature_details.values():
                if not isinstance(detail, dict):
                    continue

                if detail.get("status") in {"ERROR", "INSUFFICIENT_DATA"}:
                    return True

        return False

    def evaluate(
        self,
        drift_report: Dict[str, Any],
        current_state: ModelState,
        performance_drop: float = 0.0,
    ) -> Tuple[ModelState, RecommendedAction, str]:

        if not isinstance(drift_report, dict):
            raise TypeError("drift_report must be a dictionary.")

        if not isinstance(current_state, ModelState):
            raise TypeError("current_state must be a ModelState value.")

        if (
            isinstance(performance_drop, bool)
            or not isinstance(performance_drop, (int, float))
            or not math.isfinite(performance_drop)
        ):
            raise ValueError("performance_drop must be a finite number.")

        performance_drop = float(performance_drop)

        drift_detected = bool(
            drift_report.get("overall_drift_detected", False)
        )

        # Priority 1: Invalid incoming data must be investigated first.
        if self._has_data_quality_issue(drift_report):
            return (
                ModelState.DATA_QUALITY_ISSUE,
                RecommendedAction.INVESTIGATE_DATA,
                "Incoming data has schema errors, invalid features, or insufficient observations. "
                "Investigate and correct the data before making retraining decisions."
            )

        # Priority 2: A degraded model still requires retraining.
        if current_state == ModelState.DEGRADED:
            return (
                ModelState.DEGRADED,
                RecommendedAction.TRIGGER_RETRAIN,
                "Model remains degraded. Retraining is required."
            )

        # Priority 3: Recover from a previously detected data-quality issue.
        if current_state == ModelState.DATA_QUALITY_ISSUE:
            if performance_drop > self.performance_drop_threshold:
                return (
                    ModelState.DEGRADED,
                    RecommendedAction.TRIGGER_RETRAIN,
                    "Data quality has recovered, but significant performance degradation remains. "
                    "Retraining is required."
                )

            if drift_detected:
                return (
                    ModelState.INVESTIGATING,
                    RecommendedAction.MONITOR_CLOSELY,
                    "Data quality has recovered. Drift remains, but performance is stable. "
                    "Monitoring closely."
                )

            return (
                ModelState.HEALTHY,
                RecommendedAction.NONE,
                "Data quality has recovered and no significant issues remain."
            )

        # Priority 4: Normal evidence-based decision logic.
        if current_state == ModelState.HEALTHY:
            if drift_detected and performance_drop > self.performance_drop_threshold:
                return (
                    ModelState.DEGRADED,
                    RecommendedAction.TRIGGER_RETRAIN,
                    "Drift and significant performance degradation detected. Retraining required."
                )

            if drift_detected:
                return (
                    ModelState.INVESTIGATING,
                    RecommendedAction.MONITOR_CLOSELY,
                    "Drift detected but performance is stable. Monitoring closely to avoid unnecessary retraining."
                )

            return (
                ModelState.HEALTHY,
                RecommendedAction.NONE,
                "No significant issues detected."
            )

        if current_state == ModelState.INVESTIGATING:
            if performance_drop > self.performance_drop_threshold:
                return (
                    ModelState.DEGRADED,
                    RecommendedAction.TRIGGER_RETRAIN,
                    "Investigation confirmed significant performance degradation. Retraining required."
                )

            return (
                ModelState.HEALTHY,
                RecommendedAction.NONE,
                "Investigation complete: performance remains stable. Returning to healthy state."
            )

        return (
            current_state,
            RecommendedAction.NONE,
            "No decision was made."
        )
