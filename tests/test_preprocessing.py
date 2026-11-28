import numpy as np
import pandas as pd
import pytest

from app.core.preprocessing import build_preprocessor


def test_preprocessor_handles_numeric_and_categorical_features():
    X = pd.DataFrame({
        "age": [20, 30, np.nan, 40],
        "city": ["Jammu", "Delhi", "Jammu", "Srinagar"]
    })

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    assert transformed.shape[0] == 4
    assert transformed.shape[1] >= 4
    assert np.isfinite(transformed).all()


def test_preprocessor_handles_missing_values():
    X = pd.DataFrame({
        "income": [10000, np.nan, 30000, 40000],
        "category": ["A", None, "B", "A"]
    })

    preprocessor = build_preprocessor(X)
    transformed = preprocessor.fit_transform(X)

    assert np.isfinite(transformed).all()
    assert transformed.shape[0] == len(X)


def test_preprocessor_handles_unseen_categories():
    train = pd.DataFrame({
        "city": ["Jammu", "Delhi", "Srinagar"],
        "age": [20, 30, 40]
    })

    new_data = pd.DataFrame({
        "city": ["Mumbai", "Delhi"],
        "age": [25, 35]
    })

    preprocessor = build_preprocessor(train)
    preprocessor.fit(train)

    transformed = preprocessor.transform(new_data)

    assert transformed.shape[0] == 2
    assert transformed.shape[1] == len(
        preprocessor.get_feature_names_out()
    )
    assert np.isfinite(transformed).all()


def test_preprocessor_does_not_modify_original_data():
    X = pd.DataFrame({
        "age": [20, np.nan, 40],
        "city": ["A", "B", "A"]
    })

    original = X.copy(deep=True)

    preprocessor = build_preprocessor(X)
    preprocessor.fit_transform(X)

    pd.testing.assert_frame_equal(X, original)


def test_preprocessor_rejects_duplicate_columns():
    X = pd.DataFrame(
        [[20, 30], [40, 50]],
        columns=["age", "age"]
    )

    with pytest.raises(ValueError, match="duplicate"):
        build_preprocessor(X)


def test_preprocessor_rejects_infinite_numeric_values():
    X = pd.DataFrame({
        "age": [20, np.inf, 40]
    })

    with pytest.raises(ValueError, match="infinite"):
        build_preprocessor(X)


def test_preprocessor_rejects_datetime_features():
    X = pd.DataFrame({
        "date": pd.to_datetime([
            "2026-01-01",
            "2026-01-02"
        ])
    })

    with pytest.raises(ValueError, match="Datetime"):
        build_preprocessor(X)


def test_extract_datetime_features_decomposes_dates():
    from app.core.preprocessing import extract_datetime_features

    df = pd.DataFrame({
        "date_col": pd.to_datetime(["2026-05-10", "2026-11-20"]),
        "value": [10.5, 20.2]
    })

    processed = extract_datetime_features(df)
    assert "date_col" not in processed.columns
    assert "date_col_year" in processed.columns
    assert "date_col_month" in processed.columns
    assert "date_col_day" in processed.columns
    assert "date_col_dayofweek" in processed.columns
    assert list(processed["date_col_year"]) == [2026, 2026]
    assert list(processed["date_col_month"]) == [5, 11]
    assert "value" in processed.columns

