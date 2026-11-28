from __future__ import annotations

import io
import math
import os
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import joblib

from app.core.preprocessing import extract_datetime_features
from app.adapters.sklearn_adapter import SklearnAdapter
from app.registry.model_registry import (
    get_champion,
    list_models,
    register_model,
    promote_model,
)
from app.registry.deployment import load_registered_model, predict_with_model
from app.monitoring.drift import DriftDetector
from app.monitoring.data_quality import (
    validate_dataframe,
    compare_schemas,
    profile_dataframe,
)
from app.monitoring.alerts import generate_alerts, evaluate_run_health
from app.decision_engine.engine import (
    DecisionEngine,
    ModelState,
    RecommendedAction,
)
from app.evaluation.evaluator import ModelEvaluator
from app.training.trainer import CandidateTrainer
from app.persistence.store import save_analysis_run, PROJECT_ROOT


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Model Pulse | Real-World ML Monitoring",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SELF-SEEDING STARTUP (Ephemeral Cloud Deployment)
# ============================================================

@st.cache_resource(show_spinner=False)
def _ensure_self_seeded():
    from app.seed import run_seed
    return run_seed()

_ensure_self_seeded()


# ============================================================
# THEME STYLING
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
        padding-top: 1.5rem;
        padding-bottom: 3rem;
        max-width: 1550px;
    }

    [data-testid="stSidebar"] {
        background: #0b1423;
        border-right: 1px solid var(--border);
    }

    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #14233a, #0e192b);
        border: 1px solid var(--border);
        padding: 16px 20px;
        border-radius: 14px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.25);
    }

    [data-testid="stMetricLabel"] {
        color: #a5b4ca !important;
        font-size: 0.85rem !important;
    }

    [data-testid="stMetricValue"] {
        color: #f1f5ff !important;
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.6rem !important;
    }

    .hero {
        background: linear-gradient(135deg, rgba(20, 35, 58, 0.9), rgba(11, 20, 35, 0.95));
        border: 1px solid var(--border);
        padding: 24px 28px;
        border-radius: 16px;
        margin-bottom: 22px;
        position: relative;
        overflow: hidden;
    }

    .hero::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0; height: 3px;
        background: linear-gradient(90deg, #35d5e8, #5685ff);
    }

    .eyebrow {
        color: #35d5e8;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 6px;
    }

    .hero-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.85rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 6px;
    }

    .hero-subtitle {
        color: #94a3b8;
        font-size: 0.95rem;
        max-width: 900px;
        line-height: 1.45;
    }

    .info-card {
        background: linear-gradient(145deg, #132238, #0e192a);
        border: 1px solid var(--border);
        border-radius: 14px;
        padding: 18px 22px;
        margin-bottom: 14px;
    }

    .info-label {
        font-size: 0.75rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 1.2px;
        font-weight: 600;
    }

    .info-value {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 1.45rem;
        font-weight: 700;
        color: #f1f5ff;
        margin: 4px 0;
    }

    .info-description {
        font-size: 0.85rem;
        color: #a0aec0;
        line-height: 1.4;
    }

    .status-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .status-healthy { background: rgba(54, 211, 153, 0.15); color: #36d399; border: 1px solid rgba(54, 211, 153, 0.4); }
    .status-investigating { background: rgba(251, 191, 36, 0.15); color: #fbbf24; border: 1px solid rgba(251, 191, 36, 0.4); }
    .status-degraded { background: rgba(251, 113, 133, 0.15); color: #fb7185; border: 1px solid rgba(251, 113, 133, 0.4); }
    .status-quality { background: rgba(168, 85, 247, 0.15); color: #c084fc; border: 1px solid rgba(168, 85, 247, 0.4); }

    div[data-testid="stFileUploader"] {
        background: rgba(18, 34, 55, .55);
        border: 1px dashed rgba(53, 213, 232, .35);
        border-radius: 12px;
        padding: 10px;
    }

    button[data-baseweb="tab"] {
        color: #a9b9ce;
        font-weight: 500;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #35d5e8 !important;
        font-weight: 700;
    }

    hr {
        border-color: var(--border);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================

DEFAULT_STATE = {
    "done": False,
    "workflow_mode": "monitor",
    "active_model_name": None,
    "active_model_version": None,
    "active_model_id": None,
    "active_model_object": None,
    "task_type": "classification",
    "ref_df": None,
    "new_df": None,
    "target_col": None,
    "feature_cols": [],
    "has_production_labels": False,
    "reference_metrics": {},
    "new_metrics": {},
    "performance_drop": 0.0,
    "drift_report": {},
    "quality_report": {},
    "schema_report": {},
    "decision_state": None,
    "recommended_action": None,
    "decision_reason": "",
    "health_score": 100,
    "health_label": "Healthy",
    "alerts": [],
    "predictions_df": None,
    "analysis_result": {},
    "model_pulse_result": {},
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_badge_class(state_val: str) -> str:
    s = str(state_val).upper()
    if "HEALTHY" in s:
        return "status-healthy"
    if "INVESTIGATING" in s:
        return "status-investigating"
    if "DEGRADED" in s:
        return "status-degraded"
    if "QUALITY" in s:
        return "status-quality"
    return "status-investigating"


def safe_format(val: Any, decimals: int = 4) -> str:
    if val is None:
        return "N/A"
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return "N/A"
        return f"{f:.{decimals}f}"
    except (TypeError, ValueError):
        return str(val)


# ============================================================
# SIDEBAR NAVIGATION & SETTINGS
# ============================================================

with st.sidebar:
    st.markdown("## ⚡ Model Pulse")
    st.caption("Production ML Monitoring & Governance")
    st.divider()

    st.markdown("### Operational Mode")
    workflow_mode = st.radio(
        "Choose Mode",
        options=["⚡ Monitor Existing Model", "🛠️ Bootstrap / Train Model"],
        index=0 if st.session_state.workflow_mode == "monitor" else 1,
        help="Switch between monitoring a deployed/pre-trained model vs. training an initial model from scratch.",
    )
    st.session_state.workflow_mode = "monitor" if "Monitor" in workflow_mode else "bootstrap"

    st.divider()
    st.markdown("### Engine Settings")
    perf_drop_threshold = st.slider(
        "Performance Drop Threshold",
        min_value=0.01,
        max_value=0.20,
        value=0.05,
        step=0.01,
        format="%.2f",
        help="Minimum metric degradation needed to flag model degradation.",
    )

    alpha_drift = st.slider(
        "Drift Significance (α)",
        min_value=0.01,
        max_value=0.10,
        value=0.05,
        step=0.01,
        format="%.2f",
        help="Significance level for KS-test and multiple-testing corrections.",
    )

    st.divider()
    st.markdown("### Active Champion")
    champ_cls = get_champion("classification")
    champ_reg = get_champion("regression")

    if champ_cls:
        st.success(f"Classification: **{champ_cls['model_name']}** ({champ_cls['version']})")
    else:
        st.caption("Classification: *No champion registered*")

    if champ_reg:
        st.success(f"Regression: **{champ_reg['model_name']}** ({champ_reg['version']})")
    else:
        st.caption("Regression: *No champion registered*")

    st.divider()
    st.caption("Model Pulse v2.0 · Real-World ML Engine")


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="hero">
        <div class="eyebrow">ML MONITORING &amp; OBSERVABILITY PLATFORM</div>
        <div class="hero-title">Model Pulse — Real-World ML Monitoring</div>
        <div class="hero-subtitle">
            Inspect pre-trained models against live production batches, catch statistical feature drift, 
            detect silent data quality degradation, and make evidence-based retraining decisions.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# WORKFLOW A: MONITOR EXISTING MODEL (PRIMARY REAL-WORLD FLOW)
# ============================================================

if st.session_state.workflow_mode == "monitor":
    st.subheader("1. Configure Model & Monitoring Datasets")

    col_model, col_ref, col_prod = st.columns(3)

    # 1. Model Selection
    with col_model:
        st.markdown("**A. Model Source**")
        model_source = st.radio(
            "Select Model Source",
            options=["Registry Champion / Candidate", "Upload Pre-Trained File"],
            label_visibility="collapsed",
        )

        selected_model_obj = None
        selected_model_name = "CustomModel"
        selected_model_version = "1.0.0"
        selected_model_id = None
        task_type = "classification"

        if model_source == "Registry Champion / Candidate":
            registered_list = list_models()
            if not registered_list:
                st.warning("No models found in the Registry. Upload a pre-trained file or switch to Bootstrap mode.")
            else:
                # Sort so that CHAMPION models are always at the top of the dropdown
                registered_list = sorted(
                    registered_list,
                    key=lambda m: (
                        0 if str(m.get("status")).upper() == "CHAMPION" else 1,
                        -pd.to_datetime(m.get("created_at", "1970-01-01")).timestamp()
                    )
                )

                model_choices = {
                    f"{'🏆 ' if m.get('status') == 'CHAMPION' else '🔹 '}{m['model_name']} ({m['version']}) [{m['status']}] - {m['task_type']}": m
                    for m in registered_list
                }
                chosen_key = st.selectbox("Choose registered model", list(model_choices.keys()), index=0)
                m_record = model_choices[chosen_key]

                try:
                    loaded_model, metadata = load_registered_model(m_record["model_id"])
                    selected_model_obj = loaded_model
                    selected_model_name = metadata.get("model_name", m_record["model_name"])
                    selected_model_version = metadata.get("version", m_record["version"])
                    selected_model_id = m_record["model_id"]
                    task_type = metadata.get("task_type", m_record["task_type"])
                    st.info(f"Loaded: **{selected_model_name}** | Type: **{task_type}**")
                except Exception as exc:
                    st.error(f"Error loading model: {exc}")

        else:
            model_file = st.file_uploader(
                "Upload .joblib or .pkl model artifact",
                type=["joblib", "pkl"],
                help="Upload a fitted scikit-learn Pipeline or estimator.",
            )
            task_type = st.selectbox("Task type", ["classification", "regression"])
            if model_file is not None:
                try:
                    bytes_io = io.BytesIO(model_file.read())
                    selected_model_obj = joblib.load(bytes_io)
                    selected_model_name = Path(model_file.name).stem
                    selected_model_version = "uploaded"
                    st.success(f"Model artifact loaded: {type(selected_model_obj).__name__}")
                except Exception as exc:
                    st.error(f"Could not load artifact: {exc}")

    # 2. Reference / Baseline Data
    with col_ref:
        st.markdown("**B. Reference / Baseline Data**")
        ref_source = st.radio("Reference Source", ["Use Demo Dataset", "Upload CSV"], horizontal=True)

        ref_df = None
        if ref_source == "Upload CSV":
            ref_file = st.file_uploader("Upload reference baseline CSV", type=["csv"], key="ref_uploader")
            if ref_file is not None:
                try:
                    raw_ref = pd.read_csv(ref_file)
                    ref_df = extract_datetime_features(raw_ref)
                    st.caption(f"Loaded {len(ref_df):,} baseline rows.")
                except Exception as e:
                    st.error(f"CSV error: {e}")
        else:
            demo_options = {
                "Customer Churn Baseline (1,000 rows)": PROJECT_ROOT / "data" / "demo" / "customer_churn_reference_baseline.csv",
                "Phase 3 General Demo (600 rows)": PROJECT_ROOT / "data" / "phase3_demo_dataset.csv",
            }
            available_demos = {k: v for k, v in demo_options.items() if v.is_file()}
            if available_demos:
                chosen_demo = st.selectbox("Select Demo Baseline", list(available_demos.keys()))
                ref_df = pd.read_csv(available_demos[chosen_demo])
                st.caption(f"Using {chosen_demo} ({len(ref_df):,} rows).")
            else:
                st.warning("Demo dataset not found. Please upload CSV.")

        ref_target_col = None
        if ref_df is not None and not ref_df.empty:
            ref_target_col = st.selectbox(
                "Target column (in reference data)",
                options=list(ref_df.columns),
                index=len(ref_df.columns) - 1,
            )

    # 3. Production / Inference Data
    with col_prod:
        st.markdown("**C. Live Production / Inference Batch**")
        prod_source = st.radio("Production Source", ["Use Demo Batch", "Upload CSV"], horizontal=True)

        prod_df = None
        if prod_source == "Upload CSV":
            prod_file = st.file_uploader(
                "Upload new production CSV batch",
                type=["csv"],
                key="prod_uploader",
                help="Upload the new batch of live inference data to monitor.",
            )
            if prod_file is not None:
                try:
                    raw_prod = pd.read_csv(prod_file)
                    prod_df = extract_datetime_features(raw_prod)
                    st.caption(f"Loaded {len(prod_df):,} production rows.")
                except Exception as e:
                    st.error(f"CSV error: {e}")
        else:
            prod_demo_options = {
                "Customer Churn (🚨 Drifted Batch - Younger, Lower Credit)": PROJECT_ROOT / "data" / "demo" / "customer_churn_production_drifted.csv",
                "Customer Churn (✅ Healthy Stable Batch)": PROJECT_ROOT / "data" / "demo" / "customer_churn_production_healthy.csv",
            }
            available_prod_demos = {k: v for k, v in prod_demo_options.items() if v.is_file()}
            if available_prod_demos:
                chosen_p = st.selectbox("Select Demo Production Batch", list(available_prod_demos.keys()))
                prod_df = pd.read_csv(available_prod_demos[chosen_p])
                st.caption(f"Using {chosen_p} ({len(prod_df):,} rows).")
            else:
                st.warning("Demo production batch not found. Please upload CSV.")

        has_ground_truth = False
        if prod_df is not None and ref_target_col:
            if ref_target_col in prod_df.columns:
                has_ground_truth = st.checkbox(
                    f"Production data includes actual '{ref_target_col}' ground truth",
                    value=True,
                    help="Uncheck if this is an unlabeled production batch.",
                )
            else:
                st.info(f"Target '{ref_target_col}' not in production data (Unlabeled inference batch).")

    # Run Analysis Button
    st.divider()
    can_run = (selected_model_obj is not None) and (ref_df is not None) and (prod_df is not None)

    col_btn, col_hint = st.columns([1, 3])
    with col_btn:
        start_monitoring = st.button(
            "⚡ Monitor Model & Data",
            type="primary",
            use_container_width=True,
            disabled=not can_run,
        )
    with col_hint:
        if not can_run:
            missing_items = []
            if selected_model_obj is None:
                missing_items.append("model")
            if ref_df is None:
                missing_items.append("reference data")
            if prod_df is None:
                missing_items.append("production data")
            st.caption(f"Ready when you provide: {', '.join(missing_items)}.")
        else:
            st.caption("Ready to run statistical drift tests, quality profiling, and evidence-based health evaluation.")

    if start_monitoring and can_run:
        with st.spinner("Executing real-world model monitoring analysis..."):
            try:
                # 1. Prepare Features & Target
                target_col = ref_target_col
                y_ref = ref_df[target_col] if target_col in ref_df.columns else None
                y_reference = y_ref if y_ref is not None else pd.Series(dtype=float)
                X_ref = ref_df.drop(columns=[target_col]) if target_col in ref_df.columns else ref_df.copy()

                if has_ground_truth and target_col in prod_df.columns:
                    y_prod = prod_df[target_col]
                    X_prod = prod_df.drop(columns=[ref_target_col])
                else:
                    y_prod = None
                    X_prod = prod_df.copy()

                # Align features to model expectations
                common_features = [c for c in X_ref.columns if c in X_prod.columns]
                if not common_features:
                    raise ValueError("No common features between reference and production data.")

                X_ref_features = X_ref[common_features].copy()
                X_prod_features = X_prod[common_features].copy()

                # Wrap model with adapter for standardized prediction and input validation
                adapter = SklearnAdapter(
                    model_path=selected_model_obj,
                    expected_features=common_features,
                    model_name=selected_model_name,
                    version=selected_model_version,
                )

                # 2. Run Inference on Production Data
                prod_predictions = adapter.predict(X_prod_features)
                prod_probabilities = None
                if adapter.task_type == "classification" and hasattr(selected_model_obj, "predict_proba"):
                    try:
                        prod_probabilities = adapter.predict_proba(X_prod_features)
                    except Exception:
                        pass

                predictions_df = pd.DataFrame({"prediction": prod_predictions})
                if prod_probabilities is not None:
                    predictions_df = pd.concat([predictions_df, prod_probabilities], axis=1)

                # 3. Model Evaluation
                evaluator = ModelEvaluator()
                ref_eval = evaluator.evaluate(
                    model=selected_model_obj,
                    X=X_ref_features,
                    y_true=y_ref,
                    task_type=task_type,
                ) if y_ref is not None else {"metrics": {}}

                reference_metrics = ref_eval.get("metrics", {})
                new_metrics = {}
                performance_drop = 0.0

                metric_key = "f1_score" if task_type == "classification" else "rmse"

                if has_ground_truth and y_prod is not None:
                    prod_eval = evaluator.evaluate(
                        model=selected_model_obj,
                        X=X_prod_features,
                        y_true=y_prod,
                        task_type=task_type,
                    )
                    new_metrics = prod_eval.get("metrics", {})

                    ref_score = reference_metrics.get(metric_key, 0.0)
                    prod_score = new_metrics.get(metric_key, 0.0)

                    if task_type == "classification":
                        performance_drop = max(0.0, float(ref_score) - float(prod_score))
                    else:
                        # For regression (RMSE), higher error is worse
                        performance_drop = max(0.0, float(prod_score) - float(ref_score))

                # 4. Data Drift Detection
                drift_detector = DriftDetector(significance_level=alpha_drift)
                drift_report = drift_detector.detect(
                    reference_df=X_ref_features,
                    new_df=X_prod_features,
                )

                # 5. Data Quality & Schema Comparison
                schema_report = compare_schemas(reference=X_ref_features, current=X_prod_features)
                quality_report = validate_dataframe(df=prod_df, reference=ref_df)

                # 6. Decision Engine Evaluation
                engine = DecisionEngine(performance_drop_threshold=perf_drop_threshold)
                decision_state, recommended_action, decision_reason = engine.evaluate(
                    drift_report=drift_report,
                    current_state=ModelState.HEALTHY,
                    performance_drop=performance_drop,
                )

                # 7. Health Score & Alerts
                run_payload = {
                    "task_type": task_type,
                    "model_state": decision_state.value,
                    "recommended_action": recommended_action.value,
                    "performance_drop": performance_drop,
                    "drift_detected": bool(drift_report.get("overall_drift_detected", False)),
                    "metric_name": metric_key,
                    "metric_value": reference_metrics.get(metric_key, 0.0),
                    "drift_report": drift_report,
                    "reference_metrics": reference_metrics,
                    "new_metrics": new_metrics,
                    "has_production_labels": has_ground_truth,
                }

                health_info = evaluate_run_health(run_payload, performance_drop_threshold=perf_drop_threshold)
                alerts = generate_alerts(run_payload, performance_drop_threshold=perf_drop_threshold)

                # 8. Persist Run to SQLite
                run_id = None
                try:
                    dataset_label = f"Ref:{len(ref_df)} | Prod:{len(prod_df)}"
                    run_id = save_analysis_run(run_payload, dataset_name=dataset_label)
                except Exception as save_err:
                    st.warning(f"Could not persist run: {save_err}")

                # 9. Store in Session State
                st.session_state.done = True
                st.session_state.active_model_name = selected_model_name
                st.session_state.active_model_version = selected_model_version
                st.session_state.active_model_id = selected_model_id
                st.session_state.active_model_object = selected_model_obj
                st.session_state.task_type = task_type
                st.session_state.ref_df = ref_df
                st.session_state.new_df = prod_df
                st.session_state.target_col = ref_target_col
                st.session_state.feature_cols = common_features
                st.session_state.has_production_labels = has_ground_truth
                st.session_state.reference_metrics = reference_metrics
                st.session_state.new_metrics = new_metrics
                st.session_state.performance_drop = performance_drop
                st.session_state.drift_report = drift_report
                st.session_state.quality_report = quality_report
                st.session_state.schema_report = schema_report
                st.session_state.decision_state = decision_state
                st.session_state.recommended_action = recommended_action
                st.session_state.decision_reason = decision_reason
                st.session_state.health_score = health_info.get("health_score", 100)
                st.session_state.health_label = health_info.get("health_label", "Healthy")
                st.session_state.alerts = alerts
                st.session_state.predictions_df = predictions_df

                # Data for Lifecycle Retraining Page
                analysis_result = {
                    "run_id": run_id,
                    "task_type": task_type,
                    "state": decision_state,
                    "action": recommended_action,
                    "recommended_action": recommended_action,
                    "decision_state": decision_state,
                    "decision_reason": decision_reason,
                    "performance_drop": performance_drop,
                    "primary_metric": metric_key,
                    "metric_value": reference_metrics.get(metric_key, 0.0),
                    "reference_metrics": reference_metrics,
                    "new_metrics": new_metrics,
                    "drift_report": drift_report,
                    "feature_cols": common_features,
                    "target_col": target_col,
                    "X_reference": X_ref_features,
                    "X_new": X_prod_features,
                    "y_reference": y_reference.copy(),
                    "y_new": y_prod if y_prod is not None else pd.Series(dtype=float),
                }

                st.session_state.analysis_result = analysis_result
                st.session_state.model_pulse_result = analysis_result

                st.success("Analysis complete! Real-world monitoring dashboard generated below.")

            except Exception as exc:
                st.error(f"Monitoring execution failed: {exc}")
                with st.expander("Diagnostic Traceback"):
                    st.code(traceback.format_exc())


# ============================================================
# WORKFLOW B: BOOTSTRAP / TRAIN INITIAL MODEL
# ============================================================

else:
    st.subheader("🛠️ Train & Register Initial Model (Cold Start)")
    st.caption("Upload your training dataset to train candidate models, select the highest-performing pipeline, and register it as Champion.")

    col_b1, col_b2 = st.columns(2)

    with col_b1:
        train_file = st.file_uploader("Upload Training Dataset (CSV)", type=["csv"], key="bootstrap_uploader")
        train_df = None
        if train_file is not None:
            try:
                raw_train = pd.read_csv(train_file)
                train_df = extract_datetime_features(raw_train)
                st.success(f"Loaded {len(train_df):,} rows · {len(train_df.columns)} columns")
            except Exception as e:
                st.error(f"Error reading CSV: {e}")

    with col_b2:
        if train_df is not None and not train_df.empty:
            target_candidate = st.selectbox(
                "Select Target Column",
                options=list(train_df.columns),
                index=len(train_df.columns) - 1,
            )
            bootstrap_task = st.selectbox("Task Type", ["classification", "regression"])
            model_base_name = st.text_input("Model Name", value=f"{Path(train_file.name).stem}_model")

            if st.button("🚀 Train & Register Champion", type="primary"):
                with st.spinner("Training scikit-learn candidate models with leakage-safe preprocessing..."):
                    try:
                        X_train_raw = train_df.drop(columns=[target_candidate])
                        y_train_raw = train_df[target_candidate]

                        trainer = CandidateTrainer()
                        train_result = trainer.train_candidates(
                            X=X_train_raw,
                            y=y_train_raw,
                            task_type=bootstrap_task,
                        )

                        best = train_result.get("best_candidate")
                        if not best:
                            raise RuntimeError("No candidate model passed validation.")

                        st.success(f"Best Candidate: **{best['name']}** with primary metric score: **{best['score']:.4f}**")

                        # Register model in registry
                        version_str = f"v_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        new_id = register_model(
                            model_name=model_base_name,
                            version=version_str,
                            artifact_path=best["model_path"],
                            task_type=bootstrap_task,
                            metric_name=train_result.get("primary_metric"),
                            metric_value=best["score"],
                            notes="Initial champion trained via Model Pulse Bootstrap",
                        )

                        # Promote to champion
                        promote_model(new_id)
                        st.balloons()
                        st.success(f"Successfully registered and promoted **{model_base_name}** ({version_str}) as active champion!")

                        st.info("You can now switch to '⚡ Monitor Existing Model' mode in the sidebar to monitor this model against live production batches.")

                    except Exception as e:
                        st.error(f"Training failed: {e}")
                        with st.expander("Traceback"):
                            st.code(traceback.format_exc())


# ============================================================
# RESULTS DASHBOARD (WHEN ANALYSIS IS COMPLETE)
# ============================================================

if st.session_state.done and st.session_state.workflow_mode == "monitor":
    st.divider()

    state_str = str(getattr(st.session_state.decision_state, "value", st.session_state.decision_state)).upper()
    action_str = str(getattr(st.session_state.recommended_action, "value", st.session_state.recommended_action)).upper()
    badge_cls = get_badge_class(state_str)

    drift_rep = st.session_state.drift_report or {}
    drift_detected_flag = bool(drift_rep.get("overall_drift_detected", False))
    drifted_count = len(drift_rep.get("drifted_features", []))
    total_features = drift_rep.get("total_features", len(st.session_state.feature_cols))

    # Top KPI Cards
    k1, k2, k3, k4, k5 = st.columns(5)

    with k1:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">ACTIVE MODEL</div>
                <div class="info-value">{st.session_state.active_model_name}</div>
                <div class="info-description">Ver: {st.session_state.active_model_version}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k2:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">DECISION STATE</div>
                <div class="info-value"><span class="status-badge {badge_cls}">{state_str}</span></div>
                <div class="info-description">{st.session_state.decision_reason[:45]}...</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k3:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">RECOMMENDED ACTION</div>
                <div class="info-value" style="font-size: 1.15rem; color: #35d5e8;">{action_str}</div>
                <div class="info-description">Engine advisory</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k4:
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">DATA DRIFT</div>
                <div class="info-value" style="color: {'#fb7185' if drift_detected_flag else '#36d399'};">
                    {'DETECTED' if drift_detected_flag else 'STABLE'}
                </div>
                <div class="info-description">{drifted_count} of {total_features} features drifted</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k5:
        score_color = "#36d399" if st.session_state.health_score >= 80 else ("#fbbf24" if st.session_state.health_score >= 60 else "#fb7185")
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">HEALTH SCORE</div>
                <div class="info-value" style="color: {score_color};">{st.session_state.health_score:.0f} / 100</div>
                <div class="info-description">{st.session_state.health_label}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Active Alerts Banner
    if st.session_state.alerts:
        with st.expander(f"⚠️ Active Alerts ({len(st.session_state.alerts)})", expanded=(state_str in {"DEGRADED", "DATA_QUALITY_ISSUE"})):
            for alert in st.session_state.alerts:
                sev = alert.get("severity", "INFO")
                if sev == "CRITICAL":
                    st.error(f"**[{alert.get('code')}] {alert.get('title')}**: {alert.get('message')}")
                elif sev == "WARNING":
                    st.warning(f"**[{alert.get('code')}] {alert.get('title')}**: {alert.get('message')}")
                else:
                    st.info(f"**[{alert.get('code')}] {alert.get('title')}**: {alert.get('message')}")

    # Detailed Analysis Tabs
    tab_perf, tab_drift, tab_quality, tab_features, tab_actions = st.tabs(
        [
            "📈 Performance & Predictions",
            "🔍 Feature Drift Analysis",
            "🛡️ Data Quality & Schema",
            "🧩 Feature Explorer",
            "🚀 Retraining & Lifecycle",
        ]
    )

    # 1. Performance & Predictions Tab
    with tab_perf:
        st.markdown("### Model Performance & Production Predictions")

        if st.session_state.has_production_labels and st.session_state.new_metrics:
            st.markdown("#### Baseline vs. Live Production Performance")
            ref_m = st.session_state.reference_metrics
            new_m = st.session_state.new_metrics

            all_keys = list(set(list(ref_m.keys()) + list(new_m.keys())))
            comp_rows = []
            for k in sorted(all_keys):
                rv = ref_m.get(k)
                nv = new_m.get(k)
                drop = ""
                if isinstance(rv, (int, float)) and isinstance(nv, (int, float)):
                    diff = nv - rv
                    drop = f"{diff:+.4f}"
                comp_rows.append({
                    "Metric": k,
                    "Reference Baseline": safe_format(rv),
                    "Production Batch": safe_format(nv),
                    "Change": drop,
                })

            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

            # Chart comparison
            chart_data = []
            for k in sorted(all_keys):
                if k in ref_m and isinstance(ref_m[k], (int, float)):
                    chart_data.append({"Metric": k, "Dataset": "Reference Baseline", "Value": float(ref_m[k])})
                if k in new_m and isinstance(new_m[k], (int, float)):
                    chart_data.append({"Metric": k, "Dataset": "Live Production", "Value": float(new_m[k])})

            if chart_data:
                fig = px.bar(
                    pd.DataFrame(chart_data),
                    x="Metric",
                    y="Value",
                    color="Dataset",
                    barmode="group",
                    template="plotly_dark",
                    title="Metric Comparison: Baseline vs Production",
                    color_discrete_map={"Reference Baseline": "#5685ff", "Live Production": "#35d5e8"},
                )
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)

        else:
            st.info("ℹ️ Live production batch was unlabeled. Displaying model prediction distribution across the batch:")

            preds_df = st.session_state.predictions_df
            if preds_df is not None and not preds_df.empty:
                c_p1, c_p2 = st.columns([1, 2])

                with c_p1:
                    st.metric("Total Batch Predictions", f"{len(preds_df):,}")
                    if st.session_state.task_type == "classification":
                        counts = preds_df["prediction"].value_counts().reset_index()
                        counts.columns = ["Class", "Count"]
                        st.dataframe(counts, use_container_width=True, hide_index=True)

                with c_p2:
                    if st.session_state.task_type == "classification":
                        fig_pred = px.pie(
                            counts,
                            names="Class",
                            values="Count",
                            title="Predicted Class Distribution (Production Batch)",
                            template="plotly_dark",
                            hole=0.45,
                        )
                    else:
                        fig_pred = px.histogram(
                            preds_df,
                            x="prediction",
                            nbins=40,
                            title="Regression Prediction Output Distribution",
                            template="plotly_dark",
                            color_discrete_sequence=["#35d5e8"],
                        )
                    fig_pred.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_pred, use_container_width=True)

                with st.expander("Preview Live Batch Predictions"):
                    st.dataframe(preds_df.head(50), use_container_width=True)

    # 2. Drift Analysis Tab
    with tab_drift:
        st.markdown("### Statistical Feature Drift Detection")
        st.caption("Numerical features evaluated with Kolmogorov-Smirnov test + Benjamini-Hochberg FDR correction. Categorical features evaluated with Total Variation Distance.")

        feat_details = drift_rep.get("feature_details", {})
        if feat_details:
            drift_rows = []
            for f_name, d_info in feat_details.items():
                if not isinstance(d_info, dict):
                    continue
                drift_rows.append({
                    "Feature": f_name,
                    "Type": d_info.get("type", "unknown"),
                    "Test": d_info.get("test", "N/A"),
                    "Statistic": safe_format(d_info.get("statistic")),
                    "p-value": safe_format(d_info.get("p_value")),
                    "Adj p-value (BH)": safe_format(d_info.get("adjusted_p_value")),
                    "Drift Status": "🚨 DRIFTED" if d_info.get("is_drifted") else "✅ Stable",
                })

            drift_table = pd.DataFrame(drift_rows)
            st.dataframe(drift_table, use_container_width=True, hide_index=True)

            # Drifted summary bar chart
            drifted_list = [r["Feature"] for r in drift_rows if "DRIFTED" in r["Drift Status"]]
            if drifted_list:
                st.warning(f"Drift detected in {len(drifted_list)} feature(s): {', '.join(drifted_list)}")
            else:
                st.success("All features are statistically stable within confidence thresholds.")
        else:
            st.info("No feature drift details available.")

    # 3. Data Quality & Schema Tab
    with tab_quality:
        st.markdown("### Schema Integrity & Quality Checks")

        s_rep = st.session_state.schema_report or {}
        q_rep = st.session_state.quality_report or {}

        c_q1, c_q2 = st.columns(2)
        with c_q1:
            st.markdown("#### Schema Diff")
            missing_cols = s_rep.get("missing_columns", [])
            extra_cols = s_rep.get("extra_columns", [])
            dtype_changes = s_rep.get("dtype_changes", [])

            if not missing_cols and not extra_cols and not dtype_changes:
                st.success("✅ Schema perfectly matches reference baseline.")
            else:
                if missing_cols:
                    st.error(f"Missing Columns in Production: {missing_cols}")
                if extra_cols:
                    st.info(f"Extra Columns in Production: {extra_cols}")
                if dtype_changes:
                    st.warning(f"Data Type Changes: {dtype_changes}")

        with c_q2:
            st.markdown("#### Quality Issues Identified")
            issues = q_rep.get("issues", [])
            if not issues:
                st.success("✅ No critical data quality issues identified.")
            else:
                for iss in issues[:8]:
                    st.warning(f"[{iss.get('severity')}] {iss.get('code')}: {iss.get('message')}")

    # 4. Feature Explorer Tab
    with tab_features:
        st.markdown("### Feature Distribution Explorer")
        st.caption("Visually compare baseline distribution vs live production batch for any feature.")

        feat_options = st.session_state.feature_cols
        if feat_options:
            chosen_feat = st.selectbox("Select Feature to Compare", feat_options)

            ref_vals = st.session_state.ref_df[chosen_feat].dropna() if chosen_feat in st.session_state.ref_df else None
            prod_vals = st.session_state.new_df[chosen_feat].dropna() if chosen_feat in st.session_state.new_df else None

            if ref_vals is not None and prod_vals is not None:
                if pd.api.types.is_numeric_dtype(ref_vals):
                    df_plot = pd.concat([
                        pd.DataFrame({"Value": ref_vals, "Dataset": "Reference Baseline"}),
                        pd.DataFrame({"Value": prod_vals, "Dataset": "Live Production"}),
                    ])
                    fig_dist = px.histogram(
                        df_plot,
                        x="Value",
                        color="Dataset",
                        barmode="overlay",
                        nbins=40,
                        opacity=0.65,
                        template="plotly_dark",
                        title=f"Distribution Comparison · {chosen_feat}",
                        color_discrete_map={"Reference Baseline": "#5685ff", "Live Production": "#35d5e8"},
                    )
                    fig_dist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_dist, use_container_width=True)

                else:
                    df_cat = pd.concat([
                        pd.DataFrame({"Category": ref_vals.astype(str), "Dataset": "Reference Baseline"}),
                        pd.DataFrame({"Category": prod_vals.astype(str), "Dataset": "Live Production"}),
                    ])
                    counts = df_cat.groupby(["Category", "Dataset"]).size().reset_index(name="Count")
                    fig_cat = px.bar(
                        counts,
                        x="Category",
                        y="Count",
                        color="Dataset",
                        barmode="group",
                        template="plotly_dark",
                        title=f"Category Distribution · {chosen_feat}",
                        color_discrete_map={"Reference Baseline": "#5685ff", "Live Production": "#35d5e8"},
                    )
                    fig_cat.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_cat, use_container_width=True)

    # 5. Retraining & Lifecycle Action Tab
    with tab_actions:
        st.markdown("### Evidence-Based Lifecycle Actions")
        st.markdown(
            f"""
            <div class="info-card">
                <div class="info-label">DECISION ENGINE ADVISORY</div>
                <div class="info-value">{action_str}</div>
                <div class="info-description">{st.session_state.decision_reason}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if action_str == "TRIGGER_RETRAIN":
            st.error("🚨 Model performance or data drift has exceeded degradation tolerance. Retraining is recommended.")
            st.markdown(
                """
                **Next Steps:**
                1. Navigate to **Page 6: Model Lifecycle Control** in the sidebar.
                2. Run evidence-based retraining to train challenger pipelines.
                3. The platform will automatically evaluate challengers against the champion metric gate and manage safe promotion.
                """
            )
        elif action_str == "INVESTIGATE_DATA":
            st.warning("⚠️ Critical schema or data quality issues detected in the incoming batch. Correct the data pipeline before trusting predictions.")
        elif action_str == "MONITOR_CLOSELY":
            st.info("ℹ️ Feature drift detected, but model performance remains stable. Continue monitoring without unnecessary retraining.")
        else:
            st.success("✅ Model and data are healthy. No operational interventions required.")

        st.divider()
        # Export Analysis Summary
        summary_df = pd.DataFrame([{
            "Model Name": st.session_state.active_model_name,
            "Model Version": st.session_state.active_model_version,
            "Task Type": st.session_state.task_type,
            "Health State": state_str,
            "Recommended Action": action_str,
            "Performance Drop": st.session_state.performance_drop,
            "Drift Detected": drift_detected_flag,
            "Drifted Features Count": drifted_count,
            "Timestamp": datetime.now().isoformat(),
        }])

        st.download_button(
            "📥 Download Analysis Summary CSV",
            data=summary_df.to_csv(index=False).encode("utf-8"),
            file_name="model_pulse_monitoring_summary.csv",
            mime="text/csv",
        )


# ============================================================
# EMPTY STATE (WHEN NO ANALYSIS HAS BEEN RUN)
# ============================================================

elif not st.session_state.done and st.session_state.workflow_mode == "monitor":
    st.markdown(
        """
        <div class="info-card">
            <div class="info-label">GET STARTED</div>
            <div class="info-value">Real-World Model Monitoring Workspace Ready</div>
            <div class="info-description">
                1. Select your <b>Champion Model</b> from the Registry (or upload a pre-trained model file).<br/>
                2. Provide your <b>Reference Baseline Data</b> (e.g. training set baseline).<br/>
                3. Upload a <b>Live Production Batch</b> to inspect for feature drift, data quality anomalies, and performance drop.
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
        <strong style="color:#35d5e8;">MODEL PULSE</strong>
        &nbsp; · &nbsp; Production Machine Learning Monitoring &amp; Governance
    </div>
    """,
    unsafe_allow_html=True,
)
