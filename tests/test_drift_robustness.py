import numpy as np
import pandas as pd
import pytest

from app.monitoring.drift import DriftDetector


def test_detects_strong_numerical_drift():
    rng = np.random.default_rng(42)

    reference = pd.DataFrame({
        "measurement": rng.normal(0, 1, 300)
    })

    new_data = pd.DataFrame({
        "measurement": rng.normal(2, 1, 300)
    })

    report = DriftDetector().detect(reference, new_data)
    detail = report["feature_details"]["measurement"]

    assert detail["status"] == "OK"
    assert detail["is_drifted"] is True
    assert detail["adjusted_p_value"] is not None
    assert report["overall_drift_detected"] is True


def test_small_samples_are_not_classified_as_drift():
    reference = pd.DataFrame({
        "measurement": list(range(10))
    })

    new_data = pd.DataFrame({
        "measurement": list(range(10, 20))
    })

    report = DriftDetector(min_samples=20).detect(
        reference, new_data
    )

    detail = report["feature_details"]["measurement"]

    assert detail["status"] == "INSUFFICIENT_DATA"
    assert detail["is_drifted"] is False
    assert report["overall_drift_detected"] is False


def test_detects_categorical_drift_using_tvd():
    reference = pd.DataFrame({
        "city": ["A"] * 50 + ["B"] * 50
    })

    new_data = pd.DataFrame({
        "city": ["A"] * 10 + ["B"] * 10 + ["C"] * 80
    })

    report = DriftDetector().detect(reference, new_data)
    detail = report["feature_details"]["city"]

    assert detail["test"] == "Total Variation Distance"
    assert detail["statistic"] > 0.10
    assert detail["is_drifted"] is True


def test_reports_missing_and_extra_features():
    reference = pd.DataFrame({
        "age": list(range(30)),
        "income": list(range(100, 130))
    })

    new_data = pd.DataFrame({
        "age": list(range(30)),
        "new_feature": list(range(30))
    })

    report = DriftDetector().detect(reference, new_data)

    assert report["missing_features"] == ["income"]
    assert report["extra_features"] == ["new_feature"]
    assert report["feature_details"]["income"]["status"] == "ERROR"
    assert len(report["schema_errors"]) == 1


def test_rejects_numeric_categorical_type_mismatch():
    reference = pd.DataFrame({
        "feature": list(range(30))
    })

    new_data = pd.DataFrame({
        "feature": ["A"] * 30
    })

    report = DriftDetector().detect(reference, new_data)

    assert report["feature_details"]["feature"]["status"] == "ERROR"
    assert report["schema_errors"]


def test_rejects_infinite_numeric_values():
    reference = pd.DataFrame({
        "measurement": [float("inf")] + list(range(30))
    })

    new_data = pd.DataFrame({
        "measurement": list(range(31))
    })

    report = DriftDetector().detect(reference, new_data)

    assert report["feature_details"]["measurement"]["status"] == "ERROR"


def test_benjamini_hochberg_adjustment():
    p_values = {
        "a": 0.001,
        "b": 0.01,
        "c": 0.04,
        "d": 0.20
    }

    adjusted = DriftDetector._benjamini_hochberg(p_values)

    assert adjusted["a"] <= adjusted["b"]
    assert adjusted["b"] <= adjusted["c"]
    assert adjusted["c"] <= adjusted["d"]
    assert all(0 <= value <= 1 for value in adjusted.values())


def test_rejects_duplicate_columns():
    reference = pd.DataFrame(
        [[1, 2], [3, 4]],
        columns=["age", "age"]
    )

    with pytest.raises(ValueError, match="duplicate"):
        DriftDetector().detect(reference, reference)


def test_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        DriftDetector(min_samples=1)

    with pytest.raises(ValueError):
        DriftDetector(categorical_threshold=1.5)

    with pytest.raises(ValueError):
        DriftDetector(numerical_effect_threshold=-0.1)


@pytest.mark.parametrize(
    "reference,new_data",
    [
        (
            pd.DataFrame({"value": []}),
            pd.DataFrame({"value": list(range(30))}),
        ),
        (
            pd.DataFrame(index=range(30)),
            pd.DataFrame({"value": list(range(30))}),
        ),
        (
            pd.DataFrame({"value": list(range(30))}),
            pd.DataFrame(index=range(30)),
        ),
    ],
)
def test_drift_detector_rejects_missing_reference_rows_or_features(
    reference, new_data
):
    with pytest.raises(ValueError):
        DriftDetector().detect(reference, new_data)
