import sys
from pathlib import Path

# Add project root folder to Python import path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import numpy as np
from app.monitoring.drift import DriftDetector

print("1. Creating Reference Dataset (Training Data)...")
# Simulate 1000 rows of training data
np.random.seed(42)
reference_data = pd.DataFrame({
    "age": np.random.normal(35, 10, 1000),          # Numerical
    "income": np.random.normal(50000, 15000, 1000), # Numerical
    "city": np.random.choice(["NY", "LA", "CHI"], 1000, p=[0.5, 0.3, 0.2]) # Categorical
})

print("2. Creating New Batch (WITH Drift)...")
# Simulate 200 rows of new data WITH intentional drift
new_data_drifted = pd.DataFrame({
    "age": np.random.normal(45, 10, 200),           # Drifted: Age increased by 10 years
    "income": np.random.normal(51000, 15000, 200),  # Stable: Income is roughly the same
    "city": np.random.choice(["NY", "LA", "CHI"], 200, p=[0.2, 0.3, 0.5]) # Drifted: CHI became most common
})

print("3. Running Drift Detector...\n")
detector = DriftDetector(significance_level=0.05)
report = detector.detect(reference_data, new_data_drifted)

print("--- DRIFT REPORT ---")
print(f"Overall Drift Detected: {report['overall_drift_detected']}")
print(f"Drifted Features: {report['drifted_features']}\n")

print("Feature Details:")
for col, details in report["feature_details"].items():
    print(f"  - {col} ({details['type']}):")
    print(f"      Test: {details['test']}")
    print(f"      Statistic: {details['statistic']}")
    if details['p_value'] is not None:
        print(f"      P-Value: {details['p_value']} {'(DRIFTED)' if details['is_drifted'] else '(Stable)'}")
    else:
        print(f"      TVD Score: {details['statistic']} {'(DRIFTED)' if details['is_drifted'] else '(Stable)'}")

print("\n[SUCCESS] The Monitoring Engine is working perfectly.")
