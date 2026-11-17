import sys
from pathlib import Path

# Add project root folder to Python import path
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

from app.adapters.sklearn_adapter import SklearnAdapter


print("1. Training a dummy model...")

# Create dummy classification data
X, y = make_classification(
    n_samples=100,
    n_features=5,
    random_state=42
)

feature_names = [f"feat_{i}" for i in range(5)]
X_df = pd.DataFrame(X, columns=feature_names)

# Train simple dummy model
model = LogisticRegression()
model.fit(X_df, y)

# Save model
model_dir = ROOT_DIR / "data" / "models"
model_dir.mkdir(parents=True, exist_ok=True)

model_path = model_dir / "dummy_model.pkl"
joblib.dump(model, model_path)

print("2. Loading model via SklearnAdapter...")

adapter = SklearnAdapter(
    model_path=str(model_path),
    expected_features=feature_names,
    model_name="DummyFraudModel",
    version="1.0.0"
)

print("\n--- Testing Adapter Methods ---")

# Test metadata
metadata = adapter.get_metadata()
print("Metadata:")
print(metadata)

# Create new incoming data
new_data = X_df.head(3)

# Test validation
is_valid, msg = adapter.validate_input(new_data)
print(f"\nValidation: {is_valid} - {msg}")

# Test predictions
preds = adapter.predict(new_data)
print("\nPredictions:")
print(preds)

# Test probabilities
probs = adapter.predict_proba(new_data)
print("\nProbabilities:")
print(probs)

print("\n[SUCCESS] The Adapter Pattern is working perfectly.")
