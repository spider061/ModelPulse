import numpy as np
import pandas as pd
from scipy import stats
from typing import Dict, Any


class DriftDetector:
    """Statistically robust numerical and categorical drift detector."""

    def __init__(
        self,
        significance_level: float = 0.05,
        min_samples: int = 20,
        categorical_threshold: float = 0.10,
        numerical_effect_threshold: float = 0.10
    ):
        if not 0 < significance_level < 1:
            raise ValueError("significance_level must be between 0 and 1.")

        if min_samples < 2:
            raise ValueError("min_samples must be at least 2.")

        if not 0 <= categorical_threshold <= 1:
            raise ValueError("categorical_threshold must be between 0 and 1.")

        if not 0 <= numerical_effect_threshold <= 1:
            raise ValueError(
                "numerical_effect_threshold must be between 0 and 1."
            )

        self.significance_level = significance_level
        self.min_samples = min_samples
        self.categorical_threshold = categorical_threshold
        self.numerical_effect_threshold = numerical_effect_threshold

    @staticmethod
    def _benjamini_hochberg(p_values):
        """Return Benjamini-Hochberg adjusted p-values."""

        if not p_values:
            return {}

        names = list(p_values.keys())
        values = np.asarray(
            [p_values[name] for name in names],
            dtype=float
        )

        count = len(values)
        order = np.argsort(values)
        sorted_values = values[order]

        adjusted = np.empty(count, dtype=float)
        running_min = 1.0

        for index in range(count - 1, -1, -1):
            rank = index + 1
            corrected = sorted_values[index] * count / rank
            running_min = min(running_min, corrected)
            adjusted[index] = min(running_min, 1.0)

        result = {}

        for position, original_index in enumerate(order):
            result[names[original_index]] = float(adjusted[position])

        return result

    @staticmethod
    def _feature_error(message, reference_count=0, new_count=0):
        return {
            "status": "ERROR",
            "message": message,
            "reference_samples": int(reference_count),
            "new_samples": int(new_count),
            "is_drifted": False
        }

    def detect(
        self,
        reference_df: pd.DataFrame,
        new_df: pd.DataFrame
    ) -> Dict[str, Any]:

        if not isinstance(reference_df, pd.DataFrame):
            raise TypeError("reference_df must be a pandas DataFrame.")

        if not isinstance(new_df, pd.DataFrame):
            raise TypeError("new_df must be a pandas DataFrame.")

        if reference_df.columns.duplicated().any():
            raise ValueError("Reference data contains duplicate columns.")

        if new_df.columns.duplicated().any():
            raise ValueError("New data contains duplicate columns.")

        if len(reference_df.columns) == 0:
            raise ValueError(
                "reference_df must contain at least one feature."
            )

        if len(new_df.columns) == 0:
            raise ValueError(
                "new_df must contain at least one feature."
            )

        if len(reference_df.index) == 0:
            raise ValueError(
                "reference_df must contain at least one row."
            )

        missing_features = [
            col for col in reference_df.columns
            if col not in new_df.columns
        ]

        extra_features = [
            col for col in new_df.columns
            if col not in reference_df.columns
        ]

        report = {
            "total_features": len(reference_df.columns),
            "drifted_features": [],
            "feature_details": {},
            "overall_drift_detected": False,
            "missing_features": missing_features,
            "extra_features": extra_features,
            "schema_errors": [],
            "configuration": {
                "significance_level": self.significance_level,
                "min_samples": self.min_samples,
                "categorical_threshold": self.categorical_threshold,
                "numerical_effect_threshold": (
                    self.numerical_effect_threshold
                ),
                "multiple_testing_correction": "Benjamini-Hochberg"
            }
        }

        numerical_p_values = {}

        for col in reference_df.columns:

            if col not in new_df.columns:
                report["feature_details"][col] = self._feature_error(
                    "Missing in new data"
                )
                report["schema_errors"].append(
                    f"Feature '{col}' is missing in new data."
                )
                continue

            reference = reference_df[col]
            new = new_df[col]

            reference_count = int(reference.notna().sum())
            new_count = int(new.notna().sum())

            reference_numeric = pd.api.types.is_numeric_dtype(
                reference.dtype
            )
            new_numeric = pd.api.types.is_numeric_dtype(new.dtype)

            if reference_numeric != new_numeric:
                report["feature_details"][col] = self._feature_error(
                    "Feature type mismatch between reference and new data.",
                    reference_count,
                    new_count
                )
                report["schema_errors"].append(
                    f"Feature '{col}' has a numeric/categorical type mismatch."
                )
                continue

            if reference_numeric:
                feature_type = "numerical"
            else:
                feature_type = "categorical"

            ref_data = reference.dropna()
            new_data = new.dropna()

            base_detail = {
                "status": "OK",
                "type": feature_type,
                "reference_samples": reference_count,
                "new_samples": new_count,
                "reference_missing_rate": round(
                    float(reference.isna().mean()), 4
                ),
                "new_missing_rate": round(
                    float(new.isna().mean()), 4
                )
            }

            if reference_count == 0 or new_count == 0:
                report["feature_details"][col] = self._feature_error(
                    "Reference or new feature contains no valid non-null observations.",
                    reference_count,
                    new_count
                )
                continue

            if (
                reference_count < self.min_samples
                or new_count < self.min_samples
            ):
                base_detail.update({
                    "status": "INSUFFICIENT_DATA",
                    "message": (
                        f"Both datasets require at least "
                        f"{self.min_samples} valid observations."
                    ),
                    "is_drifted": False
                })
                report["feature_details"][col] = base_detail
                continue

            if feature_type == "numerical":

                ref_values = pd.to_numeric(
                    ref_data, errors="coerce"
                ).to_numpy(dtype=float)

                new_values = pd.to_numeric(
                    new_data, errors="coerce"
                ).to_numpy(dtype=float)

                if (
                    not np.isfinite(ref_values).all()
                    or not np.isfinite(new_values).all()
                ):
                    report["feature_details"][col] = self._feature_error(
                        "Numeric feature contains infinite or invalid values.",
                        reference_count,
                        new_count
                    )
                    continue

                statistic, p_value = stats.ks_2samp(
                    ref_values,
                    new_values
                )

                base_detail.update({
                    "test": "Kolmogorov-Smirnov",
                    "statistic": round(float(statistic), 6),
                    "effect_size": round(float(statistic), 6),
                    "p_value": float(p_value),
                    "adjusted_p_value": None,
                    "is_drifted": False
                })

                report["feature_details"][col] = base_detail
                numerical_p_values[col] = float(p_value)

            else:
                ref_counts = ref_data.value_counts(normalize=True)
                new_counts = new_data.value_counts(normalize=True)

                categories = list(dict.fromkeys(
                    list(ref_counts.index) + list(new_counts.index)
                ))

                ref_probs = ref_counts.reindex(
                    categories, fill_value=0.0
                ).to_numpy(dtype=float)

                new_probs = new_counts.reindex(
                    categories, fill_value=0.0
                ).to_numpy(dtype=float)

                tvd = float(
                    0.5 * np.sum(np.abs(ref_probs - new_probs))
                )

                is_drifted = bool(
                    tvd > self.categorical_threshold
                )

                base_detail.update({
                    "test": "Total Variation Distance",
                    "statistic": round(tvd, 6),
                    "effect_size": round(tvd, 6),
                    "p_value": None,
                    "adjusted_p_value": None,
                    "is_drifted": is_drifted
                })

                report["feature_details"][col] = base_detail

                if is_drifted:
                    report["drifted_features"].append(col)

        # Correct numerical p-values across all valid numerical tests.
        adjusted_values = self._benjamini_hochberg(
            numerical_p_values
        )

        for col, adjusted_p in adjusted_values.items():
            detail = report["feature_details"][col]

            detail["p_value"] = round(
                detail["p_value"], 8
            )
            detail["adjusted_p_value"] = round(
                adjusted_p, 8
            )

            statistically_significant = (
                adjusted_p < self.significance_level
            )

            practically_significant = (
                detail["effect_size"]
                >= self.numerical_effect_threshold
            )

            detail["is_drifted"] = bool(
                statistically_significant
                and practically_significant
            )

            detail["statistically_significant"] = bool(
                statistically_significant
            )

            detail["practically_significant"] = bool(
                practically_significant
            )

            if detail["is_drifted"]:
                report["drifted_features"].append(col)

        report["overall_drift_detected"] = bool(
            report["drifted_features"]
        )

        return report
