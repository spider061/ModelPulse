import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.decision_engine.engine import DecisionEngine, ModelState, RecommendedAction

def test_decision_engine_basic_scenarios():
    print("Initializing Decision Engine...")
    engine = DecisionEngine(performance_drop_threshold=0.05)

    # SCENARIO 1: Harmless Drift
    drift_report_1 = {"overall_drift_detected": True, "drifted_features": ["age"]}
    state, action, reason = engine.evaluate(drift_report_1, ModelState.HEALTHY, performance_drop=0.01)
    assert state == ModelState.INVESTIGATING
    assert action == RecommendedAction.MONITOR_CLOSELY

    # SCENARIO 2: Severe Degradation
    drift_report_2 = {"overall_drift_detected": True, "drifted_features": ["age", "income"]}
    state, action, reason = engine.evaluate(drift_report_2, ModelState.HEALTHY, performance_drop=0.15)
    assert state == ModelState.DEGRADED
    assert action == RecommendedAction.TRIGGER_RETRAIN

    # SCENARIO 3: Investigation Confirms Drop
    state, action, reason = engine.evaluate(drift_report_1, ModelState.INVESTIGATING, performance_drop=0.10)
    assert state == ModelState.DEGRADED
    assert action == RecommendedAction.TRIGGER_RETRAIN

    print("\n[SUCCESS] The Decision Engine is making evidence-based choices.")


if __name__ == "__main__":
    test_decision_engine_basic_scenarios()

