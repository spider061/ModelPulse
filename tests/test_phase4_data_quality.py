import numpy as np
import pandas as pd
import pytest

from app.monitoring.data_quality import (
    profile_dataframe,
    compare_schemas,
    validate_dataframe,
    calculate_quality_score,
    inspect_dataset,
)


def test_profile_counts_missing_duplicates_and_shape():
    df = pd.DataFrame({
        "age": [20, 30, None, 30],
        "city": ["A", "B", "C", "B"],
    })
    result = profile_dataframe(df)

    assert result["row_count"] == 4
    assert result["column_count"] == 2
    assert result["total_missing"] == 1
    assert result["duplicate_rows"] == 1


def test_profile_detects_infinite_values():
    df = pd.DataFrame({"value": [1.0, np.inf, 3.0]})
    result = profile_dataframe(df)
    assert result["infinity_count"] == 1


def test_profile_detects_constant_columns():
    df = pd.DataFrame({"constant": [7, 7, 7], "varying": [1, 2, 3]})
    result = profile_dataframe(df)
    assert "constant" in result["constant_columns"]


def test_schema_comparison_finds_missing_and_extra_features():
    reference = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    current = pd.DataFrame({"a": [1, 2], "c": [5, 6]})
    result = compare_schemas(reference, current)

    assert result["missing_columns"] == ["b"]
    assert result["extra_columns"] == ["c"]
    assert not result["schema_matches"]


def test_schema_comparison_finds_dtype_changes():
    reference = pd.DataFrame({"age": [10, 20]})
    current = pd.DataFrame({"age": ["10", "20"]})
    result = compare_schemas(reference, current)
    assert len(result["dtype_changes"]) == 1


def test_schema_comparison_finds_unseen_categories():
    reference = pd.DataFrame({"city": ["A", "B", "A"]})
    current = pd.DataFrame({"city": ["A", "C", "C"]})
    result = compare_schemas(reference, current)
    assert result["unseen_categories"][0]["examples"] == ["C"]


def test_validation_reports_infinite_and_missing_values():
    df = pd.DataFrame({
        "number": [1.0, np.inf, np.nan],
        "category": ["A", "B", "C"],
    })
    result = validate_dataframe(df)
    codes = {issue["code"] for issue in result["issues"]}

    assert "INFINITE_VALUES" in codes
    assert "MISSING_VALUES" in codes


def test_quality_score_is_bounded_and_explained():
    df = pd.DataFrame({
        "a": [1, 2, None, 4],
        "b": [5, 5, 5, 5],
    })
    result = inspect_dataset(df)
    score = result["quality_score"]

    assert 0 <= score["score"] <= 100
    assert score["is_heuristic"] is True
    assert "missing_values" in score["penalties"]


def test_clean_data_scores_excellent():
    df = pd.DataFrame({
        "age": [20, 25, 30, 35],
        "score": [0.2, 0.4, 0.6, 0.8],
    })
    result = inspect_dataset(df)
    assert result["quality_score"]["label"] == "EXCELLENT"
    assert result["quality_score"]["score"] == 100.0


def test_invalid_dataframe_inputs_are_rejected():
    with pytest.raises(TypeError):
        profile_dataframe([1, 2, 3])

    with pytest.raises(ValueError):
        profile_dataframe(pd.DataFrame())

    duplicate_columns = pd.DataFrame([[1, 2]], columns=["x", "x"])
    with pytest.raises(ValueError, match="duplicate"):
        profile_dataframe(duplicate_columns)


def test_reference_schema_is_included_in_inspection():
    reference = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    current = pd.DataFrame({"a": [3, 4], "b": ["z", "x"]})
    result = inspect_dataset(current, reference=reference)

    assert result["schema"] is not None
    assert result["schema"]["unseen_categories"][0]["feature"] == "b"


def test_invalid_thresholds_are_rejected():
    with pytest.raises(ValueError):
        profile_dataframe(
            pd.DataFrame({"x": [1, 2]}),
            high_cardinality_threshold=0,
        )

    with pytest.raises(ValueError):
        compare_schemas(
            pd.DataFrame({"x": [1]}),
            pd.DataFrame({"x": [2]}),
            max_categories_per_feature=0,
        )


@pytest.mark.parametrize(
    "invalid_limit",
    [1.5, True, "2", 0, -1],
)
def test_schema_comparison_rejects_invalid_category_limits(invalid_limit):
    reference = pd.DataFrame({"city": ["A", "B"]})
    current = pd.DataFrame({"city": ["A", "C"]})

    with pytest.raises(ValueError, match="positive integer"):
        compare_schemas(
            reference,
            current,
            max_categories_per_feature=invalid_limit,
        )


def test_schema_comparison_accepts_numpy_integer_category_limit():
    reference = pd.DataFrame({"city": ["A", "B"]})
    current = pd.DataFrame({"city": ["A", "C"]})

    result = compare_schemas(
        reference,
        current,
        max_categories_per_feature=np.int64(2),
    )

    assert result["unseen_categories"][0]["examples"] == ["C"]
