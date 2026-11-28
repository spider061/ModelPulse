
import streamlit as st
import pandas as pd

from app.training.trainer import CandidateTrainer
from app.training.retraining import run_evidence_based_retraining
from app.registry.model_registry import (
    list_models,
    get_champion,
    rollback_champion,
)

st.set_page_config(
    page_title="Model Lifecycle Control",
    page_icon="??",
    layout="wide",
)

st.title("Model Lifecycle Control")
st.caption(
    "Evidence-based retraining, challenger registration, "
    "champion promotion and rollback."
)

analysis = st.session_state.get("model_pulse_result") or st.session_state.get("analysis_result")

if not isinstance(analysis, dict):
    st.warning(
        "No monitoring analysis is available. "
        "Return to the Model Pulse dashboard, configure a model and dataset, "
        "and run an analysis first."
    )
    st.stop()

if "action" not in analysis and "recommended_action" in analysis:
    analysis["action"] = analysis["recommended_action"]
if "state" not in analysis and "decision_state" in analysis:
    analysis["state"] = analysis["decision_state"]

required = [
    "X_reference",
    "X_new",
    "y_reference",
    "y_new",
    "task_type",
    "action",
]

missing = [key for key in required if key not in analysis]

if missing:
    st.error(
        "The current analysis is missing required data: "
        + ", ".join(missing)
    )
    st.stop()

action = analysis["action"]
action_value = str(getattr(action, "value", action)).upper()
task_type = analysis["task_type"]

state = analysis.get("state")
state_value = str(getattr(state, "value", state))

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Monitoring state", state_value)

with col2:
    st.metric("Recommended action", action_value)

with col3:
    st.metric("Task type", task_type.title())

st.divider()

st.subheader("1. Evidence-based retraining")

if action_value != "TRIGGER_RETRAIN":
    st.info(
        "The decision engine has not recommended retraining. "
        "No training will be started from this analysis."
    )
else:
    st.warning(
        "Retraining is recommended by the monitoring decision. "
        "Review the data and promotion approval before proceeding."
    )

    st.write(
        "Training uses the available labeled reference and new "
        "observations together. The trainer performs its own "
        "validation split."
    )

    approve = st.checkbox(
        "I explicitly approve promotion if the challenger "
        "passes the existing champion metric gate.",
        value=False,
    )

    if st.button(
        "Run evidence-based retraining",
        type="primary",
        disabled=(action_value != "TRIGGER_RETRAIN"),
    ):
        try:
            X_training = pd.concat(
                [
                    analysis["X_reference"],
                    analysis["X_new"],
                ],
                axis=0,
            )

            y_training = pd.concat(
                [
                    pd.Series(analysis["y_reference"]),
                    pd.Series(analysis["y_new"]),
                ],
                axis=0,
            )

            with st.spinner(
                "Training candidates and registering model artifacts..."
            ):
                lifecycle_result = run_evidence_based_retraining(
                    decision={"action": action_value},
                    X=X_training,
                    y=y_training,
                    task_type=task_type,
                    trainer=CandidateTrainer(
                        test_size=0.2,
                        random_state=42,
                    ),
                    approve_promotion=approve,
                    min_samples=40,
                )

            st.session_state["model_pulse_lifecycle_result"] = (
                lifecycle_result
            )

            if lifecycle_result.get("status") == "COMPLETED":
                st.success("Retraining workflow completed.")
            else:
                st.warning(
                    lifecycle_result.get(
                        "reason",
                        lifecycle_result.get("status", "Unknown result"),
                    )
                )

        except Exception as exc:
            st.error(f"Retraining failed: {exc}")

last_result = st.session_state.get("model_pulse_lifecycle_result")

if last_result:
    st.subheader("Latest retraining evaluation & candidate benchmarking")
    
    status = last_result.get("status")
    promoted = last_result.get("promoted_model")
    best = last_result.get("best_candidate")
    primary_metric = last_result.get("primary_metric", "Metric")
    
    c_res1, c_res2, c_res3 = st.columns(3)
    with c_res1:
        st.metric("Retraining Status", status)
    with c_res2:
        if best:
            st.metric(f"Best Challenger ({primary_metric})", f"{best.get('metric_value', 0):.4f}", help=best.get("model_name"))
    with c_res3:
        if promoted:
            st.success(f"🏆 Promoted to Champion: {promoted.get('model_name')}")
        else:
            st.info(last_result.get("promotion_reason", "Candidate registered (not promoted)"))

    # Show Candidate Comparison Table
    registered_candidates = last_result.get("registered_models", [])
    if registered_candidates:
        st.markdown("#### Candidate Benchmark Performance")
        cand_df = pd.DataFrame([
            {
                "Candidate Model": c.get("model_name"),
                "Version ID": c.get("version"),
                f"Score ({primary_metric})": round(c.get("metric_value", 0), 4),
                "Status": "🏆 NEW CHAMPION" if (promoted and c.get("model_id") == promoted.get("model_id")) else "CANDIDATE",
            }
            for c in registered_candidates
        ])
        st.dataframe(cand_df, use_container_width=True, hide_index=True)
        
    st.info("💡 **Where to see your new model in action:** Open **Page 3 (Model Explainability & Deployment)** to test live predictions on this new Champion, or go back to the **Main Dashboard** where the active Champion is now updated!")

    with st.expander("Inspect Raw Lifecycle Result"):
        st.json(last_result)

st.divider()

# ------------------------------------------------------------
# 4. Registry overview.
# ------------------------------------------------------------
st.subheader("2. Model registry")

try:
    models = list_models(task_type=task_type)
    champion = get_champion(task_type)

    if champion:
        st.success(
            f"Current champion: {champion['model_name']} "
            f"({champion['version']})"
        )
        st.write(
            f"Primary metric: {champion.get('metric_name')}"
        )
        st.write(
            f"Metric value: {champion.get('metric_value')}"
        )
    else:
        st.info("No champion is currently registered for this task.")

    if models:
        st.dataframe(
            pd.DataFrame(models),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No registered models found for this task.")

except Exception as exc:
    st.error(f"Could not load model registry: {exc}")

st.divider()

# ------------------------------------------------------------
# 5. Explicit rollback control.
# ------------------------------------------------------------
st.subheader("3. Champion rollback")

st.write(
    "Rollback restores the previous champion from the latest "
    "eligible promotion event."
)

confirm_rollback = st.checkbox(
    "I understand that rollback changes the active champion.",
    key="confirm_model_pulse_rollback",
)

if st.button(
    "Rollback latest champion promotion",
    disabled=not confirm_rollback,
):
    try:
        restored = rollback_champion(task_type)

        if restored:
            st.success(
                f"Champion restored: {restored['model_name']} "
                f"({restored['version']})"
            )
        else:
            st.warning("Rollback completed, but no champion was returned.")

    except Exception as exc:
        st.error(f"Rollback failed: {exc}")
