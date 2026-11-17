import os

print("Bootstrapping Model Pulse...")

# 1. Create Directory Structure
directories = [
    "app/core", "app/adapters", "app/monitoring", 
    "app/decision_engine", "app/registry", 
    "tests", "data/models", "experiments"
]

for d in directories:
    os.makedirs(d, exist_ok=True)
    if d.startswith("app"):
        open(os.path.join(d, "__init__.py"), "w", encoding="utf-8").close()

print("Folder structure created.")

# 2. Write the Core Adapter Interface
base_code = """from abc import ABC, abstractmethod
import pandas as pd
from typing import Dict, Any, Tuple

class ModelAdapter(ABC):
    \"\"\"
    The universal interface for all models in Model Pulse.
    Any model we want to monitor MUST implement these exact methods.
    \"\"\"
    
    @abstractmethod
    def predict(self, X: pd.DataFrame) -> pd.Series:
        \"\"\"Return class predictions.\"\"\"
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        \"\"\"Return prediction probabilities.\"\"\"
        pass

    @abstractmethod
    def get_metadata(self) -> Dict[str, Any]:
        \"\"\"Return model info: version, task type, expected features, etc.\"\"\"
        pass

    @abstractmethod
    def validate_input(self, X: pd.DataFrame) -> Tuple[bool, str]:
        \"\"\"Check if incoming data matches what the model expects.\"\"\"
        pass
"""
with open("app/adapters/base.py", "w", encoding="utf-8") as f:
    f.write(base_code)

# 3. Write the Scikit-Learn Adapter
sklearn_code = """import pandas as pd
import joblib
from typing import Dict, Any, Tuple
from .base import ModelAdapter

class SklearnAdapter(ModelAdapter):
    \"\"\"
    Adapter for any scikit-learn model (LogisticRegression, RandomForest, etc.)
    \"\"\"
    def __init__(self, model_path: str, expected_features: list, model_name: str, version: str = "1.0.0"):
        self.model = joblib.load(model_path)
        self.expected_features = expected_features
        self.model_name = model_name
        self.version = version
        
        if hasattr(self.model, "predict_proba"):
            self.task_type = "classification"
        else:
            self.task_type = "regression"

    def predict(self, X: pd.DataFrame) -> pd.Series:
        is_valid, msg = self.validate_input(X)
        if not is_valid:
            raise ValueError(f"Input validation failed: {msg}")
        return pd.Series(self.model.predict(X), index=X.index, name="predictions")

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        is_valid, msg = self.validate_input(X)
        if not is_valid:
            raise ValueError(f"Input validation failed: {msg}")
        
        if self.task_type != "classification":
            raise ValueError("predict_proba is only available for classification models.")
            
        probs = self.model.predict_proba(X)
        classes = self.model.classes_
        return pd.DataFrame(probs, columns=[f"prob_{c}" for c in classes], index=X.index)

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_type": type(self.model).__name__,
            "version": self.version,
            "expected_features": self.expected_features,
            "task_type": self.task_type
        }

    def validate_input(self, X: pd.DataFrame) -> Tuple[bool, str]:
        missing_cols = set(self.expected_features) - set(X.columns)
        if missing_cols:
            return False, f"Missing required features: {missing_cols}"
        return True, "Input schema is valid."
"""
with open("app/adapters/sklearn_adapter.py", "w", encoding="utf-8") as f:
    f.write(sklearn_code)

# 4. Write the Test Script
test_code = """import pandas as pd
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_classification

# 1. Create a dummy dataset and train a quick model
print("1. Training a dummy model...")
X, y = make_classification(n_samples=100, n_features=5, random_state=42)
X_df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(5)])

model = LogisticRegression()
model.fit(X_df, y)

os.makedirs("data/models", exist_ok=True)
model_path = "data/models/dummy_model.pkl"
joblib.dump(model, model_path)

# 2. Load it using our new Model Pulse Adapter
print("2. Loading model via SklearnAdapter...")
from app.adapters.sklearn_adapter import SklearnAdapter

expected_features = [f"feat_{i}" for i in range(5)]
adapter = SklearnAdapter(
    model_path=model_path, 
    expected_features=expected_features, 
    model_name="DummyFraudModel"
)

# 3. Test the interface methods
print("\\n--- Testing Adapter Methods ---")
print("Metadata:", adapter.get_metadata())

new_data = pd.DataFrame(X[:3], columns=expected_features)

is_valid, msg = adapter.validate_input(new_data)
print(f"Validation: {is_valid} - {msg}")

preds = adapter.predict(new_data)
print(f"Predictions:\\n{preds}")

probs = adapter.predict_proba(new_data)
print(f"Probabilities:\\n{probs.head()}")

print("\\n[SUCCESS] The Adapter Pattern is working perfectly.")
"""
with open("tests/test_adapter.py", "w", encoding="utf-8") as f:
    f.write(test_code)

# 5. Create requirements.txt
reqs = """pandas
numpy
scikit-learn
joblib
"""
with open("requirements.txt", "w", encoding="utf-8") as f:
    f.write(reqs)

print("All code files generated successfully!")
print("Next step: Run 'pip install -r requirements.txt' in your terminal.")