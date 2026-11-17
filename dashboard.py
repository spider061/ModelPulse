
from __future__ import annotations

import traceback
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from app.monitoring.drift import DriftDetector
from app.decision_engine.engine import (
    DecisionEngine,
    ModelState,
    RecommendedAction,
)
from app.training.trainer import CandidateTrainer
from app.evaluation.evaluator import ModelEvaluator
from app.persistence.store import save_analysis_run


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Model Pulse | ML Monitoring",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# THEME
# ============================================================

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --background: #080d18;
        --surface: #101a2b;
        --surface-light: #16243a;
        --border: rgba(148, 163, 184, 0.15);
        --text: #e8eef9;
        --muted: #91a0b8;
        --cyan: #35d5e8;
        --blue: #5685ff;
        --green: #36d399;
        --red: #fb7185;
        --yellow: #fbbf24;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 10% 0%, rgba(36, 92, 160, .18), transparent 35%),
            radial-gradient(ellipse at 90% 10%, rgba(21, 166, 190, .10), transparent 30%),
            var(--background);
        color: var(--text);
        font-family: 'DM Sans', sans-serif;
    }

    h1, h2, h3 {
        font-family: 'Space Grotesk', sans-serif !important;
        letter-spacing: -0.5px;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    [data-testid="stSidebar"] {
        background: #0b1423;
        border-right: 1px solid var(--border);
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #14233a, #0e192b);
        border: 1px solid var(--border);
        padding: 19px;
        border-radius: 15px;
    }

    [data-testid="stMetricLabel"] {
        color: #a5b4ca !important;
    }

    [data-testid="stMetricValue"] {
        color: #f1f5ff !important;
        font-family: 'Space Grotesk', sans-serif;
    }

    .hero {
        background: linear-gradient(115deg, #132b48, #10243b 55%, #103746);
        border: 1px solid rgba(53, 213, 232, .25);
        border-radius: 20px;
        padding: 28px 32px;
        margin-bottom: 24px;
    }

    .hero-title {
        font-size: 34px;
        font-weight: 700;
        color: #f1f7ff;
        margin: 0;
    }

    .hero-subtitle {
        color: #a9bed5;
        font-size: 14px;
        margin-top: 7px;
    }

    .eyebrow {
        color: #45d9e9;
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 2px;
        text-transform: uppercase;
        margin-bottom: 8px;
    }

    .section-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 21px;
        font-weight: 600;
        margin: 12px 0 15px;
        color: #eaf2ff;
    }

    .info-card {
        background: linear-gradient(145deg, #142238, #101a2b);
        border: 1px solid var(--border);
        border-radius: 15px;
        padding: 18px;
        height: 100%;
    }

    .info-label {
        color: #9aabc3;
        font-size: 12px;
        margin-bottom: 7px;
    }

    .info-value {
        color: #edf5ff;
        font-size: 19px;
        font-weight: 700;
    }

    .info-description {
        color: #93a4bc;
        font-size: 12px;
        margin-top: 6px;
    }

    .status-pill {
        display: inline-block;
        padding: 6px 12px;
        border-radius: 30px;
        font-size: 12px;
        font-weight: 700;
        background: rgba(53, 213, 232, .12);
        color: #52ddec;
        border: 1px solid rgba(53, 213, 232, .25);
    }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(100deg, #168eaf, #386fe0);
        border: none;
        border-radius: 10px;
        font-weight: 700;
        color: white;
        padding: 10px 20px;
    }

    div.stButton > button {
        border-radius: 9px;
    }

    div[data-testid="stFileUploader"] {
        background: rgba(18, 34, 55, .65);
        border: 1px dashed rgba(53, 213, 232, .35);
        border-radius: 14px;
        padding: 12px;
    }

    button[data-baseweb="tab"] {
        color: #a9b9ce;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #48d8e9;
    }

    hr {
        border-color: var(--border);
    }

    footer {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "done": False,
    "ref_df": None,
    "new_df": None,
    "champ_metrics": {},
    "champ_name": None,
    "all_results": {},
    "best_name": None,
    "best_challenger": None,
    "drift_report": {},
    "target_col": None,
    "feature_cols": [],
    "task_type": "classification",
    "decision_state": None,
    "recommended_action": None,
    "decision_reason": "",
    "performance_drop": 0.0,
    "training_errors": {},
    "analysis_result": {},
    "dataset_name": None,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# GENERAL HELPERS
# ============================================================

def metric_table_value(value: Any) -> str:
    if value is None:
        return "N/A"

    try:
        if pd.isna(value):
            return "N/A"
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def status_description(status: Any) -> str:
    value = str(getattr(status, "value", status)).upper()

    descriptions = {
        "HEALTHY": "The model is operating within expected limits.",
        "INVESTIGATING": "Potential model changes require closer monitoring.",
        "DEGRADED": "Model performance or data behaviour indicates degradation.",
        "DATA_QUALITY_ISSUE": "Input data quality needs investigation.",
    }

    return descriptions.get(value, "Review the monitoring results.")


def align_new_features(
    reference_df: pd.DataFrame,
    new_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    common = [
        column
        for column in reference_df.columns
        if column in new_df.columns
    ]

    return (
        reference_df[common].copy(),
        new_df[common].copy(),
    )


def prepare_dataset(
    dataframe: pd.DataFrame,
    target_col: str,
) -> tuple[pd.DataFrame, pd.Series]:
    cleaned = dataframe.copy()
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(subset=[target_col])

    X = cleaned.drop(columns=[target_col])
    y = cleaned[target_col]

    # Remove columns that contain no useful information.
    X = X.loc[:, X.nunique(dropna=False) > 1]

    if X.empty:
        raise ValueError("No usable feature columns were found.")

    return X, y


def metric_card(label: str, value: Any, description: str = ""):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-label">{label}</div>
            <div class="info-value">{value}</div>
            <div class="info-description">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def make_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numerical = X.select_dtypes(include=np.number).columns.tolist()
    categorical = X.select_dtypes(exclude=np.number).columns.tolist()

    transformers = []

    if numerical:
        numeric_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(
            ("numerical", numeric_pipeline, numerical)
        )

    if categorical:
        categorical_pipeline = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, categorical)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def make_candidate_models(task_type: str) -> dict:
    if task_type == "classification":
        return {
            "Logistic Regression": LogisticRegression(
                max_iter=1500,
                class_weight="balanced",
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=42,
                max_depth=12,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=150,
                random_state=42,
                class_weight="balanced",
                n_jobs=-1,
            ),
            "Gradient Boosting": GradientBoostingClassifier(
                random_state=42,
            ),
        }

    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(
            random_state=42,
            max_depth=12,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            random_state=42,
        ),
    }


def calculate_metrics(
    model,
    X: pd.DataFrame,
    y: pd.Series,
    task_type: str,
) -> dict:
    predictions = model.predict(X)

    if task_type == "classification":
        return {
            "accuracy": float(accuracy_score(y, predictions)),
            "f1_score": float(
                f1_score(y, predictions, average="weighted", zero_division=0)
            ),
        }

    return {
        "r2_score": float(r2_score(y, predictions)),
        "mean_absolute_error": float(
            mean_absolute_error(y, predictions)
        ),
        "mean_squared_error": float(
            mean_squared_error(y, predictions)
        ),
    }


def primary_metric(metrics: dict, task_type: str) -> tuple[str, float]:
    key = "f1_score" if task_type == "classification" else "r2_score"
    return key, float(metrics.get(key, 0.0))


def train_candidate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    task_type: str,
) -> tuple[dict, dict]:
    models = {}
    errors = {}

    for name, estimator in make_candidate_models(task_type).items():
        try:
            pipeline = Pipeline(
                steps=[
                    ("preprocessor", make_preprocessor(X_train)),
                    ("model", estimator),
                ]
            )
            pipeline.fit(X_train, y_train)
            models[name] = pipeline

        except Exception as exc:
            errors[name] = str(exc)

    return models, errors


def run_analysis(
    dataframe: pd.DataFrame,
    target_col: str,
    task_type: str,
    test_size: float = 0.2,
) -> dict:
    if target_col not in dataframe.columns:
        raise ValueError("The selected target column does not exist.")

    X, y = prepare_dataset(dataframe, target_col)

    if len(X) < 20:
        raise ValueError(
            "At least 20 usable rows are required for analysis."
        )

    stratify = None

    if task_type == "classification":
        if y.nunique() < 2:
            raise ValueError("Classification requires at least two target classes.")

        if y.value_counts().min() >= 2:
            stratify = y

    X_reference, X_new, y_reference, y_new = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )

    # Train the champion model on the reference partition.
    X_train, X_test, y_train, y_test = train_test_split(
        X_reference,
        y_reference,
        test_size=0.2,
        random_state=42,
        stratify=(
            y_reference
            if task_type == "classification"
            and y_reference.value_counts().min() >= 2
            else None
        ),
    )

    candidate_models, training_errors = train_candidate_models(
        X_train,
        y_train,
        task_type,
    )

    if not candidate_models:
        raise RuntimeError(
            "All candidate models failed. Check the dataset and target."
        )

    evaluator = ModelEvaluator()
    candidate_results = {}

    for name, model in candidate_models.items():
        try:
            metrics = calculate_metrics(
                model,
                X_test,
                y_test,
                task_type,
            )

            candidate_results[name] = {
                "model": model,
                "metrics": metrics,
            }

        except Exception as exc:
            training_errors[name] = str(exc)

    if not candidate_results:
        raise RuntimeError("No candidate model could be evaluated.")

    metric_name = (
        "f1_score" if task_type == "classification" else "r2_score"
    )

    best_name = max(
        candidate_results,
        key=lambda name: candidate_results[name]["metrics"].get(
            metric_name,
            float("-inf"),
        ),
    )

    champion = candidate_results[best_name]["model"]
    champion_metrics = candidate_results[best_name]["metrics"]

    # Evaluate the same champion against the held-out new partition.
    reference_metrics = calculate_metrics(
        champion,
        X_test,
        y_test,
        task_type,
    )

    new_metrics = calculate_metrics(
        champion,
        X_new,
        y_new,
        task_type,
    )

    reference_value = reference_metrics.get(metric_name, 0.0)
    new_value = new_metrics.get(metric_name, 0.0)

    performance_drop = max(
        0.0,
        reference_value - new_value,
    )

    # Detect feature drift without including the target column.
    detector = DriftDetector()
    reference_features, new_features = align_new_features(
        X_reference,
        X_new,
    )

    drift_report = detector.detect(
        reference_features,
        new_features,
    )

    # Ask the decision engine to interpret the evidence.
    engine = DecisionEngine(performance_drop_threshold=0.05)

    decision_state, recommended_action, decision_reason = engine.evaluate(
        drift_report=drift_report,
        current_state=ModelState.HEALTHY,
        performance_drop=performance_drop,
    )

    result = {
        "task_type": task_type,
        "target_col": target_col,
        "feature_cols": list(X.columns),
        "y_reference": y_reference.copy(),
        "champ_name": best_name,
        "champ_metrics": champion_metrics,
        "reference_metrics": reference_metrics,
        "new_metrics": new_metrics,
        "performance_drop": performance_drop,
        "all_results": {
            name: item["metrics"]
            for name, item in candidate_results.items()
        },
        "best_name": best_name,
        "best_challenger": candidate_results[best_name]["model"],
        "drift_report": drift_report,
        "decision_state": decision_state,
        "recommended_action": recommended_action,
        "decision_reason": decision_reason,
        "training_errors": training_errors,
        "candidate_models": {
            name: item["model"]
            for name, item in candidate_results.items()
        },
        "reference_rows": len(X_reference),
        "new_rows": len(X_new),
    }

    return result


# ============================================================
# DRIFT REPORT HELPERS
# ============================================================

def get_drift_summary(report: Any) -> dict:
    if not isinstance(report, dict):
        return {}

    return report


def drift_detected(report: dict) -> bool:
    return bool(
        report.get("overall_drift_detected", False)
        or report.get("drift_detected", False)
    )


def get_decision_text(value: Any) -> str:
    return str(getattr(value, "value", value))


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("## ⚡ Model Pulse")
    st.caption("Machine Learning Monitoring Platform")
    st.divider()

    st.markdown("### Analysis configuration")
    st.caption("Configure your dataset before running analysis.")

    test_size = st.slider(
        "New data percentage",
        min_value=10,
        max_value=40,
        value=20,
        step=5,
        help="Percentage of the dataset reserved as new data.",
    )

    st.divider()

    st.markdown("### Platform modules")
    st.markdown(
        """
        - Data ingestion
        - Model evaluation
        - Drift detection
        - Decision engine
        - Champion / Challenger
        - Monitoring history
        """
    )

    st.divider()
    st.caption("Model Pulse · ML Lifecycle Intelligence")


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">MACHINE LEARNING OPERATIONS</div>
        <div class="hero-title">Model Pulse</div>
        <div class="hero-subtitle">
            Monitor model performance, detect data drift,
            evaluate challengers and make evidence-based decisions.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# DATA UPLOAD
# ============================================================

left, right = st.columns([1.5, 1])

with left:
    st.markdown(
        '<div class="section-heading">Dataset ingestion</div>',
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload your CSV dataset",
        type=["csv"],
        help="Upload a tabular dataset containing features and a target column.",
    )

with right:
    st.markdown(
        '<div class="section-heading">Platform status</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="info-card">
            <div class="info-label">MONITORING ENGINE</div>
            <div class="info-value">Ready</div>
            <div class="info-description">
                Waiting for dataset analysis
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if uploaded_file is not None:
    try:
        dataframe = pd.read_csv(uploaded_file)

        if dataframe.empty:
            st.error("The uploaded CSV contains no rows.")
            st.stop()

        dataframe.columns = dataframe.columns.astype(str)

        st.success(
            f"Dataset loaded: {uploaded_file.name} "
            f"· {len(dataframe):,} rows · {len(dataframe.columns)} columns"
        )

        st.markdown(
            '<div class="section-heading">Analysis settings</div>',
            unsafe_allow_html=True,
        )

        settings_left, settings_right, settings_extra = st.columns(3)

        with settings_left:
            target_col = st.selectbox(
                "Target column",
                options=list(dataframe.columns),
                index=len(dataframe.columns) - 1,
            )

        with settings_right:
            task_type = st.selectbox(
                "Machine learning task",
                options=["classification", "regression"],
                index=0,
            )

        with settings_extra:
            st.metric(
                "Features",
                max(0, len(dataframe.columns) - 1),
            )

        with st.expander("Preview uploaded dataset"):
            st.dataframe(
                dataframe.head(10),
                use_container_width=True,
            )

            st.write("Dataset information")
            st.dataframe(
                pd.DataFrame(
                    {
                        "Column": dataframe.columns,
                        "Data type": [
                            str(dtype) for dtype in dataframe.dtypes
                        ],
                        "Missing values": [
                            int(value)
                            for value in dataframe.isna().sum().values
                        ],
                        "Unique values": [
                            int(value)
                            for value in dataframe.nunique(dropna=False).values
                        ],
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        run_button = st.button(
            "⚡ Run Model Analysis",
            type="primary",
            use_container_width=True,
        )

        if run_button:
            with st.spinner(
                "Training candidates, evaluating performance and detecting drift..."
            ):
                try:
                    result = run_analysis(
                        dataframe=dataframe,
                        target_col=target_col,
                        task_type=task_type,
                        test_size=test_size / 100,
                    )

                    st.session_state.done = True
                    st.session_state.ref_df = dataframe.copy()
                    st.session_state.new_df = dataframe.copy()
                    st.session_state.champ_metrics = result["champ_metrics"]
                    st.session_state.champ_name = result["champ_name"]
                    st.session_state.all_results = result["all_results"]
                    st.session_state.best_name = result["best_name"]
                    st.session_state.best_challenger = result["best_challenger"]
                    st.session_state.drift_report = result["drift_report"]
                    st.session_state.target_col = target_col
                    st.session_state.feature_cols = result["feature_cols"]
                    st.session_state.task_type = task_type
                    st.session_state.decision_state = result["decision_state"]
                    st.session_state.recommended_action = result["recommended_action"]
                    st.session_state.decision_reason = result["decision_reason"]
                    st.session_state.performance_drop = result["performance_drop"]
                    st.session_state.training_errors = result["training_errors"]
                    st.session_state.analysis_result = result
                    st.session_state.dataset_name = uploaded_file.name

                    try:
                        run_id = save_analysis_run(
                            result,
                            dataset_name=uploaded_file.name,
                        )
                        st.session_state.analysis_result["run_id"] = run_id
                    except Exception as persistence_error:
                        st.warning(
                            "Analysis completed, but monitoring history "
                            f"could not be saved: {persistence_error}"
                        )

                    st.success("Analysis completed successfully.")

                except Exception as exc:
                    st.session_state.done = False
                    st.error(f"Analysis failed: {exc}")

                    with st.expander("Technical details"):
                        st.code(traceback.format_exc())

    except Exception as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")


# ============================================================
# RESULTS DASHBOARD
# ============================================================

if st.session_state.done:
    result = st.session_state.analysis_result

    st.divider()
    st.markdown(
        '<div class="section-heading">Monitoring overview</div>',
        unsafe_allow_html=True,
    )

    state_text = get_decision_text(st.session_state.decision_state)
    action_text = get_decision_text(st.session_state.recommended_action)

    drift_flag = drift_detected(st.session_state.drift_report)

    metric_key = (
        "f1_score"
        if st.session_state.task_type == "classification"
        else "r2_score"
    )

    primary_value = st.session_state.champ_metrics.get(
        metric_key,
        0.0,
    )

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        st.metric(
            "Champion model",
            st.session_state.champ_name,
        )

    with k2:
        st.metric(
            "Primary performance",
            f"{primary_value:.4f}",
        )

    with k3:
        st.metric(
            "Performance drop",
            f"{st.session_state.performance_drop:.4f}",
        )

    with k4:
        st.metric(
            "Data drift",
            "Detected" if drift_flag else "Not detected",
        )

    st.markdown("### Model health decision")

    decision_col, action_col = st.columns(2)

    with decision_col:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">CURRENT MODEL STATE</div>
                <div class="info-value">{state_text}</div>
                <div class="info-description">
                    {status_description(state_text)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with action_col:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">RECOMMENDED ACTION</div>
                <div class="info-value">{action_text}</div>
                <div class="info-description">
                    {st.session_state.decision_reason}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # ========================================================
    # TABS
    # ========================================================

    tab_performance, tab_models, tab_drift, tab_features, tab_quality = st.tabs(
        [
            "📈 Performance",
            "🏆 Model comparison",
            "🔍 Drift analysis",
            "🧩 Feature explorer",
            "📋 Data quality & preview",
        ]
    )

    # --------------------------------------------------------
    # PERFORMANCE
    # --------------------------------------------------------

    with tab_performance:
        st.markdown("### Champion performance")

        reference_metrics = result.get("reference_metrics", {})
        new_metrics = result.get("new_metrics", {})

        metric_names = list(reference_metrics.keys())

        if metric_names:
            comparison = pd.DataFrame(
                {
                    "Metric": metric_names,
                    "Reference": [
                        reference_metrics[name] for name in metric_names
                    ],
                    "New data": [
                        new_metrics.get(name, np.nan)
                        for name in metric_names
                    ],
                }
            )

            st.dataframe(
                comparison,
                use_container_width=True,
                hide_index=True,
            )

            long_comparison = comparison.melt(
                id_vars="Metric",
                var_name="Dataset",
                value_name="Value",
            )

            fig = px.bar(
                long_comparison,
                x="Metric",
                y="Value",
                color="Dataset",
                barmode="group",
                template="plotly_dark",
                title="Reference vs new data performance",
            )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend_title="",
            )

            st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("No performance metrics are available.")

        st.caption(
            "Performance comparisons use the same champion model "
            "evaluated on separate reference and new-data partitions."
        )

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    with tab_models:
        st.markdown("### Champion vs challenger models")

        model_results = st.session_state.all_results

        if model_results:
            model_table = pd.DataFrame(model_results).T
            model_table.index.name = "Model"
            model_table = model_table.reset_index()

            st.dataframe(
                model_table,
                use_container_width=True,
                hide_index=True,
            )

            if metric_key in model_table.columns:
                fig = px.bar(
                    model_table,
                    x="Model",
                    y=metric_key,
                    color="Model",
                    template="plotly_dark",
                    title=f"Candidate comparison · {metric_key}",
                )

                fig.update_layout(
                    showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                )

                st.plotly_chart(fig, use_container_width=True)

            st.success(
                f"Selected champion: {st.session_state.best_name}"
            )

        else:
            st.info("No candidate model results are available.")

        if st.session_state.training_errors:
            with st.expander("Models with training errors"):
                for name, error in st.session_state.training_errors.items():
                    st.warning(f"{name}: {error}")

    # --------------------------------------------------------
    # DRIFT ANALYSIS
    # --------------------------------------------------------

    with tab_drift:
        st.markdown("### Data drift report")

        report = get_drift_summary(
            st.session_state.drift_report
        )

        if not report:
            st.info("No drift report is available.")
        else:
            overall = drift_detected(report)

            if overall:
                st.warning("Overall drift was detected.")
            else:
                st.success("No overall drift was detected.")

            if "overall_drift_detected" in report:
                st.metric(
                    "Overall drift status",
                    "Detected" if report["overall_drift_detected"] else "Stable",
                )

            if "schema_errors" in report:
                st.write("Schema errors")
                st.write(report.get("schema_errors", []))

            if "missing_features" in report:
                st.write("Missing features")
                st.write(report.get("missing_features", []))

            if "feature_details" in report:
                details = report["feature_details"]

                if isinstance(details, dict) and details:
                    rows = []

                    for feature, information in details.items():
                        if isinstance(information, dict):
                            rows.append(
                                {
                                    "Feature": feature,
                                    **information,
                                }
                            )
                        else:
                            rows.append(
                                {
                                    "Feature": feature,
                                    "Details": str(information),
                                }
                            )

                    st.dataframe(
                        pd.DataFrame(rows),
                        use_container_width=True,
                        hide_index=True,
                    )

            with st.expander("Full drift report"):
                st.json(report)

    # --------------------------------------------------------
    # FEATURE EXPLORER
    # --------------------------------------------------------

    with tab_features:
        st.markdown("### Feature explorer")

        original_data = st.session_state.ref_df
        feature_columns = st.session_state.feature_cols

        if original_data is not None and feature_columns:
            selected_feature = st.selectbox(
                "Choose a feature",
                options=feature_columns,
            )

            feature_data = original_data[selected_feature]

            left, right = st.columns(2)

            with left:
                st.metric(
                    "Unique values",
                    int(feature_data.nunique(dropna=True)),
                )

            with right:
                st.metric(
                    "Missing values",
                    int(feature_data.isna().sum()),
                )

            if pd.api.types.is_numeric_dtype(feature_data):
                fig = px.histogram(
                    original_data,
                    x=selected_feature,
                    nbins=35,
                    template="plotly_dark",
                    title=f"Distribution of {selected_feature}",
                )
            else:
                counts = (
                    feature_data.astype(str)
                    .value_counts()
                    .head(20)
                    .reset_index()
                )
                counts.columns = ["Value", "Count"]

                fig = px.bar(
                    counts,
                    x="Value",
                    y="Count",
                    template="plotly_dark",
                    title=f"Top values · {selected_feature}",
                )

            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )

            st.plotly_chart(fig, use_container_width=True)

            st.write("Feature statistics")

            if pd.api.types.is_numeric_dtype(feature_data):
                st.dataframe(
                    feature_data.describe().to_frame("Value"),
                    use_container_width=True,
                )
            else:
                st.dataframe(
                    feature_data.astype(str)
                    .value_counts()
                    .head(20)
                    .rename("Count")
                    .to_frame(),
                    use_container_width=True,
                )

    # --------------------------------------------------------
    # DATA QUALITY
    # --------------------------------------------------------

    with tab_quality:
        st.markdown("### Dataset quality")

        original_data = st.session_state.ref_df

        if original_data is not None:
            total_cells = original_data.size
            missing_cells = int(original_data.isna().sum().sum())

            completeness = (
                100 * (1 - missing_cells / total_cells)
                if total_cells
                else 0
            )

            q1, q2, q3, q4 = st.columns(4)

            with q1:
                st.metric("Total rows", f"{len(original_data):,}")

            with q2:
                st.metric("Total columns", len(original_data.columns))

            with q3:
                st.metric("Missing values", f"{missing_cells:,}")

            with q4:
                st.metric("Completeness", f"{completeness:.2f}%")

            quality_rows = []

            for column in original_data.columns:
                series = original_data[column]

                quality_rows.append(
                    {
                        "Column": column,
                        "Data type": str(series.dtype),
                        "Missing": int(series.isna().sum()),
                        "Missing %": round(
                            float(series.isna().mean() * 100),
                            2,
                        ),
                        "Unique": int(series.nunique(dropna=True)),
                    }
                )

            st.dataframe(
                pd.DataFrame(quality_rows),
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("### Dataset preview")

            st.dataframe(
                original_data.head(30),
                use_container_width=True,
                hide_index=True,
            )

    # ========================================================
    # EXPORT
    # ========================================================

    st.divider()

    st.markdown("### Analysis report")

    report_download = pd.DataFrame(
        [
            {
                "Dataset": st.session_state.dataset_name,
                "Task": st.session_state.task_type,
                "Target": st.session_state.target_col,
                "Champion": st.session_state.champ_name,
                "Model state": state_text,
                "Recommended action": action_text,
                "Performance drop": st.session_state.performance_drop,
                "Drift detected": drift_flag,
            }
        ]
    )

    st.download_button(
        "Download analysis summary",
        data=report_download.to_csv(index=False).encode("utf-8"),
        file_name="model_pulse_analysis.csv",
        mime="text/csv",
    )


# ============================================================
# EMPTY STATE
# ============================================================

else:
    st.markdown(
        """
        <div class="info-card">
            <div class="eyebrow">GET STARTED</div>
            <div class="info-value">Your monitoring workspace is ready.</div>
            <div class="info-description">
                Upload a CSV dataset to train candidate models,
                evaluate performance, inspect data drift and
                generate a model health decision.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#71839d; font-size:12px; padding:12px;">
        <strong style="color:#48d8e9;">MODEL PULSE</strong>
        &nbsp; · &nbsp; Intelligent ML Monitoring & Lifecycle Platform
    </div>
    """,
    unsafe_allow_html=True,
)