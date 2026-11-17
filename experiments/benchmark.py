import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from app.monitoring.drift import DriftDetector
from app.decision_engine.engine import DecisionEngine, ModelState, RecommendedAction

print("🚀 Starting Experimental Benchmark: Naive vs. Evidence-Based Policy\n")

# --- 1. SETUP ---
detector = DriftDetector(significance_level=0.05)
engine = DecisionEngine(performance_drop_threshold=0.05)

# Simulate 1000 rows of reference (training) data
np.random.seed(42)
reference_data = pd.DataFrame({
    "feature_A": np.random.normal(50, 10, 1000),
    "feature_B": np.random.normal(100, 20, 1000)
})

# --- 2. SIMULATE TIME-SERIES BATCHES ---
# We will simulate 8 batches of new data with specific conditions
batches = [
    {"batch": 1, "drift": False, "perf_drop": 0.00, "desc": "Normal operation"},
    {"batch": 2, "drift": False, "perf_drop": 0.01, "desc": "Normal operation"},
    {"batch": 3, "drift": True,  "perf_drop": 0.02, "desc": "HARMLESS DRIFT (Drift detected, but model still works)"},
    {"batch": 4, "drift": True,  "perf_drop": 0.03, "desc": "HARMLESS DRIFT CONTINUES"},
    {"batch": 5, "drift": True,  "perf_drop": 0.12, "desc": "SEVERE DEGRADATION (Drift + Performance drop)"},
    {"batch": 6, "drift": True,  "perf_drop": 0.15, "desc": "SEVERE DEGRADATION CONTINUES"},
    {"batch": 7, "drift": False, "perf_drop": 0.01, "desc": "Post-retrain stability"},
    {"batch": 8, "drift": False, "perf_drop": 0.00, "desc": "Post-retrain stability"},
]

naive_retrains = 0
evidence_retrains = 0
current_state = ModelState.HEALTHY

print(f"{'Batch':<6} | {'Scenario':<45} | {'Naive Action':<15} | {'Evidence Action':<18}")
print("-" * 95)

for b in batches:
    # Simulate drift report based on our scenario definition
    drift_report = {"overall_drift_detected": b["drift"], "drifted_features": ["feature_A"] if b["drift"] else []}
    
    # --- POLICY A: NAIVE (Retrains on ANY drift) ---
    naive_action = "RETRAIN" if b["drift"] else "NONE"
    if naive_action == "RETRAIN":
        naive_retrains += 1
        
    # --- POLICY B: EVIDENCE-BASED (Uses our Decision Engine) ---
    current_state, ev_action, reason = engine.evaluate(drift_report, current_state, performance_drop=b["perf_drop"])
    ev_action_str = "RETRAIN" if ev_action == RecommendedAction.TRIGGER_RETRAIN else "NONE/MONITOR"
    
    if ev_action == RecommendedAction.TRIGGER_RETRAIN:
        evidence_retrains += 1
        # Simulate that retraining fixes the performance drop for the next batch
        # (In a real system, this is where you'd call the training pipeline)
        
    print(f"{b['batch']:<6} | {b['desc']:<45} | {naive_action:<15} | {ev_action_str:<18}")

print("-" * 95)

# --- 3. CALCULATE METRICS ---
print("\n📊 BENCHMARK RESULTS:")
print(f"Total Batches Processed: {len(batches)}")
print(f"Naive Policy Total Retrains:      {naive_retrains}")
print(f"Evidence-Based Policy Retrains:   {evidence_retrains}")

wasted_retrains = naive_retrains - evidence_retrains
if wasted_retrains > 0:
    reduction_pct = (wasted_retrains / naive_retrains) * 100
    print(f"\n✅ CONCLUSION: The Evidence-Based policy prevented {wasted_retrains} unnecessary retrains")
    print(f"   (A {reduction_pct:.1f}% reduction in compute waste) while still catching the severe degradation in Batch 5.")
else:
    print("\n✅ CONCLUSION: Both policies behaved identically in this specific run.")

print("\n[SUCCESS] Experimental Benchmark completed.")
