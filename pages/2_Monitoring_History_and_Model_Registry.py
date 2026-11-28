"""Monitoring history and model registry interface."""

from pathlib import Path

import pandas as pd
import streamlit as st

from app.persistence.store import get_recent_runs, get_run_count
from app.registry.model_registry import (
    get_champion,
    list_models,
    promote_model,
    register_model,
    rollback_champion,
    prune_unregistered_artifacts,
)


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "data" / "models"

st.set_page_config(
    page_title="Model Pulse | History & Registry",
    page_icon="📊",
    layout="wide"
)

@st.cache_resource(show_spinner=False)
def _ensure_self_seeded():
    from app.seed import run_seed
    return run_seed()

_ensure_self_seeded()

st.title("Monitoring History & Model Registry")
st.caption("Persistent experiment history and controlled model version management.")

history_tab, registry_tab = st.tabs([
    "Monitoring history",
    "Model registry"
])

with history_tab:
    st.subheader("Historical monitoring runs")

    try:
        runs = get_recent_runs(limit=500)
        total = get_run_count()

        a, b = st.columns(2)
        a.metric("Saved analysis runs", total)
        b.metric("Runs displayed", len(runs))

        if runs:
            display_columns = [
                "created_at",
                "dataset_name",
                "task_type",
                "model_state",
                "recommended_action",
                "performance_drop",
                "drift_detected",
                "primary_metric",
                "metric_value",
            ]

            history = pd.DataFrame(runs)
            available = [c for c in display_columns if c in history.columns]

            st.dataframe(
                history[available],
                use_container_width=True,
                hide_index=True
            )

            with st.expander("Inspect a saved analysis"):
                selected = st.selectbox(
                    "Choose an analysis",
                    options=[r["run_id"] for r in runs],
                    format_func=lambda run_id: next(
                        (
                            f'{r.get("dataset_name") or "Dataset"} — '
                            f'{r.get("created_at", "")}'
                            for r in runs if r["run_id"] == run_id
                        ),
                        run_id
                    )
                )

                record = next(r for r in runs if r["run_id"] == selected)
                st.json(record["payload_json"])

        else:
            st.info(
                "No saved analyses yet. Run an analysis on the main "
                "dashboard; new runs will appear here automatically."
            )

    except Exception as exc:
        st.error(f"Could not load monitoring history: {exc}")


with registry_tab:
    st.subheader("Registered models")

    try:
        models = list_models()

        if models:
            st.dataframe(
                pd.DataFrame(models)[[
                    "model_name",
                    "version",
                    "task_type",
                    "metric_name",
                    "metric_value",
                    "status",
                    "created_at",
                    "artifact_path",
                ]],
                use_container_width=True,
                hide_index=True
            )

            col_prune, _ = st.columns([1, 2])
            with col_prune:
                if st.button("🧹 Clean Unused Artifacts", help="Delete unregistered .joblib/.pkl files from data/models"):
                    deleted = prune_unregistered_artifacts(dry_run=False)
                    if deleted:
                        st.success(f"Cleaned up {len(deleted)} unreferenced artifact(s).")
                        st.rerun()
                    else:
                        st.info("No unreferenced artifacts found.")
        else:
            st.info("No models registered yet.")

        st.divider()
        st.subheader("Register a trained model")

        artifacts = []
        if MODEL_DIR.exists():
            artifacts = sorted(
                list(MODEL_DIR.glob("*.joblib")) +
                list(MODEL_DIR.glob("*.pkl")),
                key=lambda p: p.stat().st_mtime,
                reverse=True
            )

        if not artifacts:
            st.info(
                "No model artifacts were found in data/models. "
                "Run model training on the main dashboard first."
            )
        else:
            with st.form("register_model_form"):
                artifact = st.selectbox(
                    "Model artifact",
                    artifacts,
                    format_func=lambda p: p.name
                )

                model_name = st.text_input(
                    "Model name",
                    value=artifact.stem.split("_")[0]
                )

                version = st.text_input(
                    "Version",
                    value=artifact.stem
                )

                task_type = st.selectbox(
                    "Task type",
                    ["classification", "regression"]
                )

                metric_name = st.text_input("Metric name (optional)")
                metric_value = st.number_input(
                    "Metric value (optional; enter 0 if unknown)",
                    value=0.0,
                    format="%.6f"
                )

                notes = st.text_input("Notes (optional)")

                submitted = st.form_submit_button(
                    "Register candidate model",
                    type="primary"
                )

                if submitted:
                    try:
                        register_model(
                            model_name=model_name,
                            version=version,
                            artifact_path=artifact,
                            task_type=task_type,
                            metric_name=metric_name or None,
                            metric_value=metric_value if metric_name else None,
                            notes=notes or None,
                        )
                        st.success("Model registered as CANDIDATE.")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Registration failed: {exc}")

        st.divider()
        st.subheader("Champion management")

        selected_task = st.selectbox(
            "Model task",
            ["classification", "regression"],
            key="registry_task"
        )

        champion = get_champion(selected_task)

        if champion:
            st.success(
                f'Current champion: {champion["model_name"]} '
                f'(version {champion["version"]})'
            )
        else:
            st.warning("No champion is currently registered for this task.")

        eligible = [
            model for model in list_models(task_type=selected_task)
            if model["status"] != "CHAMPION"
        ]

        if eligible:
            chosen = st.selectbox(
                "Candidate to promote",
                eligible,
                format_func=lambda m: (
                    f'{m["model_name"]} — {m["version"]} '
                    f'[{m["status"]}]'
                ),
                key="promotion_candidate"
            )

            if st.button("Promote selected model to champion"):
                try:
                    promote_model(chosen["model_id"])
                    st.success("Champion promotion completed.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Promotion failed: {exc}")

        if champion:
            st.warning(
                "Rollback restores the previous champion from the latest "
                "promotion. It does not retrain or alter model files."
            )

            if st.button("Rollback latest promotion"):
                try:
                    previous = rollback_champion(selected_task)
                    if previous:
                        st.success(
                            f'Rollback complete. Active champion: '
                            f'{previous["model_name"]} ({previous["version"]})'
                        )
                    else:
                        st.success(
                            "Rollback complete. There is no previous champion."
                        )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Rollback failed: {exc}")

    except Exception as exc:
        st.error(f"Could not load model registry: {exc}")
