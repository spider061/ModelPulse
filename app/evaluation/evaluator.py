import pandas as pd
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from typing import Dict, Any


class ModelEvaluator:
    """Evaluates classification and regression models."""

    def __init__(self):
        self.metrics = {}

    def evaluate(
        self,
        model,
        X: pd.DataFrame,
        y_true: pd.Series,
        task_type: str = "classification"
    ) -> Dict[str, Any]:

        try:
            y_true = np.asarray(y_true).ravel()
            y_pred = np.asarray(model.predict(X)).ravel()

            if len(y_true) == 0:
                raise ValueError("Cannot evaluate an empty dataset.")

            if len(y_true) != len(y_pred):
                raise ValueError(
                    "Prediction count does not match target count."
                )

            results = {
                "task_type": task_type,
                "num_samples": len(y_true),
                "metrics": {}
            }

            if task_type == "classification":
                labels = np.unique(y_true)
                average = "binary" if len(labels) == 2 else "weighted"
                metric_options = {
                    "average": average,
                    "zero_division": 0
                }
                if len(labels) == 2:
                    metric_options["pos_label"] = labels[-1]

                results["metrics"] = {
                    "accuracy": round(
                        accuracy_score(y_true, y_pred), 4
                    ),
                    "precision": round(
                        precision_score(
                            y_true, y_pred,
                            **metric_options
                        ), 4
                    ),
                    "recall": round(
                        recall_score(
                            y_true, y_pred,
                            **metric_options
                        ), 4
                    ),
                    "f1_score": round(
                        f1_score(
                            y_true, y_pred,
                            **metric_options
                        ), 4
                    )
                }

                if hasattr(model, "predict_proba"):
                    try:
                        probabilities = model.predict_proba(X)

                        if len(labels) == 2:
                            results["metrics"]["roc_auc"] = round(
                                roc_auc_score(
                                    y_true,
                                    probabilities[
                                        list(getattr(model, "classes_", labels)).index(labels[-1])
                                    ]
                                ), 4
                            )
                        else:
                            results["metrics"]["roc_auc"] = round(
                                roc_auc_score(
                                    y_true,
                                    probabilities,
                                    multi_class="ovr",
                                    average="weighted"
                                ), 4
                            )
                    except (ValueError, IndexError):
                        results["metrics"]["roc_auc"] = None

                cm = confusion_matrix(y_true, y_pred)

                if len(labels) == 2 and cm.shape == (2, 2):
                    results["confusion_matrix"] = {
                        "true_negatives": int(cm[0, 0]),
                        "false_positives": int(cm[0, 1]),
                        "false_negatives": int(cm[1, 0]),
                        "true_positives": int(cm[1, 1])
                    }
                else:
                    results["confusion_matrix"] = {
                        "labels": labels.tolist(),
                        "matrix": cm.tolist()
                    }

            elif task_type == "regression":
                mse = mean_squared_error(y_true, y_pred)

                results["metrics"] = {
                    "mse": round(float(mse), 4),
                    "rmse": round(float(np.sqrt(mse)), 4),
                    "mae": round(
                        float(mean_absolute_error(y_true, y_pred)), 4
                    ),
                    "r2_score": round(
                        float(r2_score(y_true, y_pred)), 4
                    )
                }

            else:
                raise ValueError(
                    f"Unsupported task type: {task_type}"
                )

            self.metrics = results["metrics"]
            return results

        except Exception as error:
            return {
                "error": str(error),
                "metrics": {}
            }

    def compare_models(
        self,
        champion_metrics: Dict[str, Any],
        challenger_metrics: Dict[str, Any],
        primary_metric: str = "f1_score"
    ) -> Dict[str, Any]:

        comparison = {
            "champion": champion_metrics.get("metrics", {}),
            "challenger": challenger_metrics.get("metrics", {}),
            "recommendation": "",
            "reason": ""
        }

        champ_score = champion_metrics.get(
            "metrics", {}
        ).get(primary_metric)

        chall_score = challenger_metrics.get(
            "metrics", {}
        ).get(primary_metric)

        if champ_score is None or chall_score is None:
            comparison["recommendation"] = "INCONCLUSIVE"
            comparison["reason"] = (
                f"Cannot compare models: {primary_metric} is unavailable."
            )
            return comparison

        if chall_score > champ_score:
            improvement = (
                ((chall_score - champ_score) / abs(champ_score)) * 100
                if champ_score != 0 else 0
            )
            comparison["recommendation"] = "PROMOTE"
            comparison["reason"] = (
                f"Challenger outperforms champion by "
                f"{improvement:.2f}% on {primary_metric}"
            )

        elif chall_score < champ_score:
            degradation = (
                ((champ_score - chall_score) / abs(champ_score)) * 100
                if champ_score != 0 else 0
            )
            comparison["recommendation"] = "REJECT"
            comparison["reason"] = (
                f"Challenger underperforms champion by "
                f"{degradation:.2f}% on {primary_metric}"
            )

        else:
            comparison["recommendation"] = "KEEP_CHAMPION"
            comparison["reason"] = (
                "Models perform equally. Keeping current champion."
            )

        return comparison
