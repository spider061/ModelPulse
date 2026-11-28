import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from pandas.api.types import (
    is_numeric_dtype,
    is_datetime64_any_dtype,
)


def extract_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Automatically detect and decompose datetime columns into numerical features:
    year, month, day, dayofweek.
    Returns a new DataFrame with datetime columns decomposed into numerical components.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    result = df.copy()
    for col in list(result.columns):
        series = result[col]
        if is_datetime64_any_dtype(series.dtype):
            dt = pd.to_datetime(series)
            result[f"{col}_year"] = dt.dt.year
            result[f"{col}_month"] = dt.dt.month
            result[f"{col}_day"] = dt.dt.day
            result[f"{col}_dayofweek"] = dt.dt.dayofweek
            result = result.drop(columns=[col])
        elif series.dtype == object and not series.empty:
            try:
                sample = series.dropna().head(10)
                if not sample.empty:
                    pd.to_datetime(sample, errors="raise")
                    full_parsed = pd.to_datetime(series, errors="coerce")
                    if full_parsed.notna().sum() >= 0.8 * max(len(series.dropna()), 1):
                        result[f"{col}_year"] = full_parsed.dt.year
                        result[f"{col}_month"] = full_parsed.dt.month
                        result[f"{col}_day"] = full_parsed.dt.day
                        result[f"{col}_dayofweek"] = full_parsed.dt.dayofweek
                        result = result.drop(columns=[col])
            except (ValueError, TypeError, OverflowError):
                pass

    return result


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a leakage-safe preprocessing transformer for tabular data.

    Numeric features:
        Median imputation followed by standard scaling.

    Categorical features:
        Missing-value imputation followed by one-hot encoding.

    The returned transformer must be fitted only on training data.
    """

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    if X.empty:
        raise ValueError("X must contain at least one row and one feature.")

    if len(X.columns) == 0:
        raise ValueError("X must contain at least one feature.")

    if X.columns.duplicated().any():
        raise ValueError("X contains duplicate column names.")

    if not all(isinstance(column, str) for column in X.columns):
        raise ValueError("All feature column names must be strings.")

    numeric_columns = []
    categorical_columns = []

    for column in X.columns:
        dtype = X[column].dtype

        if is_datetime64_any_dtype(dtype):
            raise ValueError(
                f"Datetime feature '{column}' is not supported yet. "
                "Convert it into numerical or categorical features first."
            )

        if is_numeric_dtype(dtype):
            numeric_columns.append(column)

            values = pd.to_numeric(X[column], errors="coerce")
            finite_values = values.dropna().to_numpy(dtype=float)

            if not np.isfinite(finite_values).all():
                raise ValueError(
                    f"Numeric feature '{column}' contains infinite values."
                )
        else:
            categorical_columns.append(column)

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                ),
                ("scaler", StandardScaler())
            ]
        )

        transformers.append(
            ("numeric", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="constant",
                        fill_value="__MISSING__",
                        keep_empty_features=True
                    )
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False
                    )
                )
            ]
        )

        transformers.append(
            ("categorical", categorical_pipeline, categorical_columns)
        )

    if not transformers:
        raise ValueError("No supported numerical or categorical features found.")

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False
    )
