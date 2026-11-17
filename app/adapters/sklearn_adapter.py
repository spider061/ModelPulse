import pandas as pd
import joblib
from typing import Dict, Any, Tuple
from .base import ModelAdapter


class SklearnAdapter(ModelAdapter):
    """Adapter for scikit-learn models."""

    def __init__(
        self,
        model_path: str,
        expected_features: list,
        model_name: str,
        version: str = "1.0.0"
    ):
        self.model = joblib.load(model_path)
        self.expected_features = list(expected_features)
        self.model_name = model_name
        self.version = version

        if hasattr(self.model, "predict_proba"):
            self.task_type = "classification"
        else:
            self.task_type = "regression"

    def _prepare_input(self, X: pd.DataFrame) -> pd.DataFrame:
        is_valid, message = self.validate_input(X)
        if not is_valid:
            raise ValueError(f"Input validation failed: {message}")

        # Always pass features to the model in its expected order.
        return X.loc[:, self.expected_features]

    def predict(self, X: pd.DataFrame) -> pd.Series:
        prepared = self._prepare_input(X)
        predictions = self.model.predict(prepared)

        return pd.Series(
            predictions,
            index=X.index,
            name="predictions"
        )

    def predict_proba(self, X: pd.DataFrame) -> pd.DataFrame:
        prepared = self._prepare_input(X)

        if self.task_type != "classification":
            raise ValueError(
                "predict_proba is only available for classification models."
            )

        if not hasattr(self.model, "predict_proba"):
            raise ValueError("This model does not support predict_proba.")

        probabilities = self.model.predict_proba(prepared)
        classes = self.model.classes_

        return pd.DataFrame(
            probabilities,
            columns=[f"prob_{c}" for c in classes],
            index=X.index
        )

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "model_type": type(self.model).__name__,
            "version": self.version,
            "expected_features": self.expected_features,
            "task_type": self.task_type
        }

    def validate_input(self, X: pd.DataFrame) -> Tuple[bool, str]:
        if not isinstance(X, pd.DataFrame):
            return False, "Input must be a pandas DataFrame."

        if X.columns.duplicated().any():
            return False, "Input contains duplicate column names."

        if len(self.expected_features) != len(set(self.expected_features)):
            return False, "Model feature list contains duplicate names."

        missing = [
            col for col in self.expected_features
            if col not in X.columns
        ]

        if missing:
            return False, f"Missing required features: {missing}"

        return True, "Input schema is valid."
