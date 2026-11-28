import os
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MODELS_DIR = _PROJECT_ROOT / "data" / "models"
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
    GradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.core.preprocessing import build_preprocessor
from app.evaluation.evaluator import ModelEvaluator


class CandidateTrainer:
    """Train classification and regression models with reusable preprocessing."""

    def __init__(self, test_size=0.2, random_state=42):
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1.")

        self.test_size = test_size
        self.random_state = random_state
        self.candidates = {}

    def train_candidates(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        task_type: str = "classification"
    ):
        if task_type not in ("classification", "regression"):
            raise ValueError(
                "task_type must be classification or regression."
            )

        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a pandas DataFrame.")

        if not isinstance(y, (pd.Series, pd.DataFrame)):
            y = pd.Series(y)

        if isinstance(y, pd.DataFrame):
            if y.shape[1] != 1:
                raise ValueError("y must contain exactly one target column.")
            y = y.iloc[:, 0]

        if X.empty or X.shape[1] == 0:
            raise ValueError("X must contain rows and at least one feature.")

        if len(X) != len(y):
            raise ValueError("X and y must contain the same number of rows.")

        if X.columns.duplicated().any():
            raise ValueError("X contains duplicate feature names.")

        if not all(isinstance(column, str) for column in X.columns):
            raise ValueError("All feature names must be strings.")

        if y.isna().any():
            raise ValueError("Target contains missing values.")

        if X.isna().all(axis=1).all():
            raise ValueError("Every feature value is missing.")

        if task_type == "classification":
            class_counts = y.value_counts()

            if len(class_counts) < 2:
                raise ValueError(
                    "Classification requires at least two target classes."
                )

            stratify = (
                y
                if class_counts.min() >= 2
                and int(len(y) * self.test_size) >= len(class_counts)
                and len(y) - int(len(y) * self.test_size) >= len(class_counts)
                else None
            )

            primary_metric = "f1_score"

            models = {
                "LogisticRegression": LogisticRegression(
                    max_iter=1000,
                    random_state=self.random_state
                ),
                "DecisionTree": DecisionTreeClassifier(
                    random_state=self.random_state
                ),
                "RandomForest": RandomForestClassifier(
                    n_estimators=100,
                    random_state=self.random_state
                ),
                "GradientBoosting": GradientBoostingClassifier(
                    n_estimators=100,
                    random_state=self.random_state
                )
            }

        else:
            if not pd.api.types.is_numeric_dtype(y):
                raise ValueError(
                    "Regression target must contain numeric values."
                )

            if not pd.Series(y).map(
                lambda value: pd.notna(value) and abs(float(value)) != float("inf")
            ).all():
                raise ValueError(
                    "Regression target contains non-finite values."
                )

            stratify = None
            primary_metric = "rmse"

            models = {
                "LinearRegression": LinearRegression(),
                "DecisionTreeRegressor": DecisionTreeRegressor(
                    random_state=self.random_state
                ),
                "RandomForestRegressor": RandomForestRegressor(
                    n_estimators=100,
                    random_state=self.random_state
                ),
                "GradientBoostingRegressor": GradientBoostingRegressor(
                    n_estimators=100,
                    random_state=self.random_state
                )
            }

        if len(X) < 5:
            raise ValueError("At least 5 rows are required for training.")

        X_train, X_val, y_train, y_val = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=stratify
        )


        results = {
            "training_timestamp": datetime.now().isoformat(),
            "task_type": task_type,
            "num_training_samples": len(X_train),
            "num_validation_samples": len(X_val),
            "input_features": list(X.columns),
            "primary_metric": primary_metric,
            "candidates": {},
            "errors": {}
        }

        self.candidates = {}
        evaluator = ModelEvaluator()

        for name, estimator in models.items():
            try:
                pipeline = Pipeline(
                    steps=[
                        ("preprocessor", build_preprocessor(X_train)),
                        ("model", estimator)
                    ]
                )

                pipeline.fit(X_train, y_train)

                evaluation = evaluator.evaluate(
                    pipeline,
                    X_val,
                    y_val,
                    task_type
                )

                if "error" in evaluation:
                    results["errors"][name] = evaluation["error"]
                    continue

                score = evaluation["metrics"].get(primary_metric)

                if score is None:
                    results["errors"][name] = (
                        f"Primary metric {primary_metric} unavailable."
                    )
                    continue

                timestamp = datetime.now().strftime(
                    "%Y%m%d_%H%M%S_%f"
                )

                model_path = str(
                    _MODELS_DIR / f"candidate_{name.lower()}_{timestamp}.joblib"
                )

                _MODELS_DIR.mkdir(parents=True, exist_ok=True)
                joblib.dump(pipeline, model_path)

                results["candidates"][name] = {
                    "model_path": model_path,
                    "metrics": evaluation["metrics"],
                    "confusion_matrix": evaluation.get("confusion_matrix")
                }

                self.candidates[name] = pipeline

            except Exception as error:
                results["errors"][name] = str(error)

        best_candidate = self.select_best_candidate(
            results,
            primary_metric=primary_metric,
            lower_is_better=(task_type == "regression")
        )

        results["best_candidate"] = best_candidate

        return results

    def select_best_candidate(
        self,
        results,
        primary_metric="f1_score",
        lower_is_better=False
    ):
        best_name = None
        best_score = None

        for name, data in results["candidates"].items():
            score = data["metrics"].get(primary_metric)

            if score is None:
                continue

            if (
                best_score is None
                or (lower_is_better and score < best_score)
                or (not lower_is_better and score > best_score)
            ):
                best_name = name
                best_score = score

        if best_name is None:
            return None

        candidate = results["candidates"][best_name]

        return {
            "name": best_name,
            "model_path": candidate["model_path"],
            "metrics": candidate["metrics"],
            "score": best_score
        }

