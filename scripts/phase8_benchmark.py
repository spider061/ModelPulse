# MODEL_PULSE_PROJECT_ROOT_BOOTSTRAP
import sys
from pathlib import Path as _ProjectPath

_PROJECT_ROOT = _ProjectPath(__file__).resolve().parents[1]

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))
import argparse
import csv
import json
import os
import platform
import tempfile
import time
import tracemalloc
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import make_classification, make_regression
from sklearn.model_selection import train_test_split

from app.training.trainer import CandidateTrainer
from app.monitoring.drift import DriftDetector
from app.evaluation.evaluator import ModelEvaluator


ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "phase8"


def get_candidates(result):
    candidates = result.get("candidates", [])

    if isinstance(candidates, dict):
        return list(candidates.items())

    if isinstance(candidates, list):
        return [
            (item.get("model_name", f"candidate_{i + 1}"), item)
            for i, item in enumerate(candidates)
        ]

    raise TypeError("Unsupported candidate result format.")


def make_dataset(task, size):
    if task == "classification":
        X, y = make_classification(
            n_samples=size,
            n_features=8,
            n_informative=4,
            n_redundant=2,
            random_state=42,
        )
    else:
        X, y = make_regression(
            n_samples=size,
            n_features=8,
            n_informative=6,
            noise=10,
            random_state=42,
        )

    return (
        pd.DataFrame(X, columns=[f"feature_{i}" for i in range(8)]),
        pd.Series(y),
    )


def benchmark_one(task, size):
    X, y = make_dataset(task, size)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if task == "classification" else None,
    )

    with tempfile.TemporaryDirectory(prefix="modelpulse_phase8_") as temp:
        old_cwd = Path.cwd()
        os.chdir(temp)

        try:
            trainer = CandidateTrainer()
            evaluator = ModelEvaluator()
            detector = DriftDetector()

            tracemalloc.start()
            start = time.perf_counter()

            training_result = trainer.train_candidates(
                X_train,
                y_train,
                task_type=task,
            )

            training_time = time.perf_counter() - start
            _, peak_memory = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            candidates = get_candidates(training_result)

            valid = [
                (name, item)
                for name, item in candidates
                if isinstance(item, dict)
                and item.get("model_path")
                and Path(item["model_path"]).is_file()
            ]

            if not valid:
                raise RuntimeError(
                    f"No valid model artifact for {task}, {size} samples."
                )

            name, candidate = valid[0]
            model = joblib.load(candidate["model_path"])

            start = time.perf_counter()
            metrics = evaluator.evaluate(
                model,
                X_test,
                y_test,
                task_type=task,
            )
            evaluation_time = time.perf_counter() - start

            start = time.perf_counter()
            drift = detector.detect(X_train, X_test)
            drift_time = time.perf_counter() - start

            if not isinstance(metrics, dict):
                raise TypeError("Evaluator returned an unexpected result.")

            if not isinstance(drift, dict):
                raise TypeError("Drift detector returned an unexpected result.")

            return {
                "task": task,
                "samples": size,
                "training_samples": len(X_train),
                "test_samples": len(X_test),
                "training_seconds": round(training_time, 4),
                "evaluation_seconds": round(evaluation_time, 4),
                "drift_seconds": round(drift_time, 4),
                "candidate_count": len(candidates),
                "valid_artifacts": len(valid),
                "evaluated_candidate": str(name),
                "drift_features": len(drift),
                "peak_python_traced_mb": round(
                    peak_memory / (1024 * 1024), 3
                ),
                "metrics": metrics,
                "status": "PASS",
            }

        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            os.chdir(old_cwd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes",
        default="200,1000",
        help="Comma-separated dataset sizes",
    )
    args = parser.parse_args()

    sizes = [int(value.strip()) for value in args.sizes.split(",")]

    if not sizes or any(size < 100 for size in sizes):
        raise ValueError("Dataset sizes must be at least 100.")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("\n========== MODEL PULSE BENCHMARK ==========")
    print("Python:", platform.python_version())
    print("Pandas:", pd.__version__)
    print("NumPy:", np.__version__)
    print("Scikit-learn:", sklearn.__version__)

    for task in ("classification", "regression"):
        for size in sizes:
            print(f"\nRunning {task}: {size} rows")

            result = benchmark_one(task, size)
            results.append(result)

            print(
                "[PASS]",
                f"Training: {result['training_seconds']}s |",
                f"Evaluation: {result['evaluation_seconds']}s |",
                f"Drift: {result['drift_seconds']}s",
            )

    json_path = REPORT_DIR / "benchmark_results.json"
    csv_path = REPORT_DIR / "benchmark_summary.csv"

    json_path.write_text(
        json.dumps(results, indent=2, default=str),
        encoding="utf-8",
    )

    columns = [
        "task",
        "samples",
        "training_seconds",
        "evaluation_seconds",
        "drift_seconds",
        "candidate_count",
        "valid_artifacts",
        "evaluated_candidate",
        "drift_features",
        "peak_python_traced_mb",
        "status",
    ]

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()

        for row in results:
            writer.writerow({
                key: row.get(key)
                for key in columns
            })

    print("\n========== BENCHMARK COMPLETE ==========")
    print("JSON:", json_path)
    print("CSV:", csv_path)
    print("Successful runs:", len(results))


if __name__ == "__main__":
    main()

