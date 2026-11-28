import pandas as pd
import joblib
from typing import Dict, Any, Tuple, Optional, Union
from pathlib import Path
import io
from .base import ModelAdapter


class SklearnAdapter(ModelAdapter):
    """Adapter for scikit-learn models."""

    def __init__(
        self,
        model_path: Union[str, Path, Any],
        expected_features: Optional[list] = None,
        model_name: str = "SklearnModel",
        version: str = "1.0.0"
    ):
        if hasattr(model_path, "predict"):
            self.model = model_path
        elif hasattr(model_path, "read") or isinstance(model_path, (io.BytesIO, io.BufferedReader)):
            self.model = joblib.load(model_path)
        else:
            self.model = joblib.load(str(model_path))

        if expected_features is None:
            expected = getattr(self.model, "feature_names_in_", None)
            if expected is None and hasattr(self.model, "named_steps"):
                for step in self.model.named_steps.values():
                    expected = getattr(step, "feature_names_in_", None)
                    if expected is not None:
                        break
            self.expected_features = list(expected) if expected is not None else []
        else:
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

        # If expected features are known, pass features to the model in expected order.
        if self.expected_features:
            return X.loc[:, self.expected_features]
        return X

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
