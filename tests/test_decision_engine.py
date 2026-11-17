import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.decision_engine.engine import DecisionEngine, ModelState, RecommendedAction

print("Initializing Decision Engine...")
engine = DecisionEngine(performance_drop_threshold=0.05)

# SCENARIO 1: Harmless Drift (The "A+" Interview Answer)
print("\n--- Scenario 1: Harmless Drift ---")
print("Context: Data drifted, but model accuracy is still fine.")
drift_report_1 = {"overall_drift_detected": True, "drifted_features": ["age"]}
state, action, reason = engine.evaluate(drift_report_1, ModelState.HEALTHY, performance_drop=0.01)
print(f"State: {state.value} | Action: {action.value}")
print(f"Reason: {reason}")

# SCENARIO 2: Severe Degradation
print("\n--- Scenario 2: Severe Degradation ---")
print("Context: Data drifted AND model accuracy dropped significantly.")
drift_report_2 = {"overall_drift_detected": True, "drifted_features": ["age", "income"]}
state, action, reason = engine.evaluate(drift_report_2, ModelState.HEALTHY, performance_drop=0.15)
print(f"State: {state.value} | Action: {action.value}")
print(f"Reason: {reason}")

# SCENARIO 3: Investigation Confirms Drop
print("\n--- Scenario 3: Investigation Confirms Drop ---")
print("Context: We were investigating harmless drift, but suddenly performance dropped.")
state, action, reason = engine.evaluate(drift_report_1, ModelState.INVESTIGATING, performance_drop=0.10)
print(f"State: {state.value} | Action: {action.value}")
print(f"Reason: {reason}")

print("\n[SUCCESS] The Decision Engine is making evidence-based choices.")
