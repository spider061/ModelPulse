from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.explainability.explainer import (
    explain_global_importance,
    explain_prediction,
)
from app.registry.deployment import (
    load_registered_model,
    predict_with_model,
)
from app.registry.model_registry import list_models


st.set_page_config(
    page_title="Model Explainability | Model Pulse",
    page_icon="🔎",
    layout="wide",
)

st.title("Model Explainability & Deployment")
st.caption(
    "Inspect registered models, run predictions, and understand which "
    "features influence their outputs."
)

try:
    models = list_models()
except Exception as exc:
    st.error(f"Could not read the model registry: {exc}")
    st.stop()

if not models:
    st.warning(
        "No registered models were found. Open Monitoring History & "
        "Model Registry to register a model artifact first."
    )
    st.stop()


def field(record, key, default=""):
    if isinstance(record, dict):
        return record.get(key, default)
    try:
        return record[key]
    except (KeyError, TypeError, IndexError):
        return getattr(record, key, default)


models = sorted(
    models,
    key=lambda m: (
        0 if str(field(m, "status")).upper() == "CHAMPION" else 1,
        -pd.to_datetime(field(m, "created_at", "1970-01-01")).timestamp()
    )
)

options = {}
for record in models:
    model_id = field(record, "model_id")
    if model_id is None:
        continue
    is_champ = field(record, "status") == "CHAMPION"
    label = (
        f"{'🏆 ' if is_champ else '🔹 '}"
        f"{field(record, 'model_name', 'Model')} | "
        f"{field(record, 'version', '?')} | "
        f"{field(record, 'task_type', '?')} | "
        f"{field(record, 'status', '?')} | ID {model_id[:8]}..."
    )
    options[label] = str(model_id)

if not options:
    st.error("Registry records do not contain usable model IDs.")
    st.stop()

selected_label = st.selectbox("Select a registered model", list(options))
selected_id = options[selected_label]

try:
    model, metadata = load_registered_model(selected_id)
except Exception as exc:
    st.error(f"Could not load this model artifact: {exc}")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Model", str(metadata.get("model_name", "Unknown")))
c2.metric("Version", str(metadata.get("version", "Unknown")))
c3.metric("Registry status", str(metadata.get("status", "Unknown")))

st.divider()

uploaded = st.file_uploader(
    "Upload a CSV file for predictions and explanations",
    type=["csv"],
)

if uploaded is None:
    st.info("Upload a CSV containing the model's input features to continue.")
    st.stop()

try:
    data = pd.read_csv(uploaded)
except Exception as exc:
    st.error(f"Could not read the CSV: {exc}")
    st.stop()

if data.empty:
    st.error("The uploaded CSV contains no rows.")
    st.stop()

st.subheader("Input data")
st.dataframe(data.head(10), use_container_width=True)

try:
    prediction_result = predict_with_model(model, data)
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    st.stop()

st.subheader("Model predictions")
st.caption(
    f"Generated {prediction_result['sample_count']} predictions using "
    f"{prediction_result['feature_count']} input features."
)
predictions = prediction_result["predictions"]
st.dataframe(
    pd.DataFrame({"prediction": predictions}),
    use_container_width=True,
)

if prediction_result["probabilities"] is not None:
    with st.expander("Classification probabilities"):
        st.dataframe(
            prediction_result["probabilities"],
            use_container_width=True,
        )

st.divider()
st.subheader("Explain an individual prediction")

row_number = st.number_input(
    "Choose a row to explain",
    min_value=1,
    max_value=len(data),
    value=1,
    step=1,
)
background = data.head(min(len(data), 100))
try:
    local = explain_prediction(
        model,
        data.iloc[[int(row_number) - 1]],
        background=background,
    )
    st.metric("Predicted output", local["prediction"])
    st.caption(
        f"Selected prediction score: {local['baseline_score']:.5f}"
    )
    st.write(local["interpretation"])
    local_table = pd.DataFrame(local["feature_impacts"])
    st.dataframe(local_table, use_container_width=True)
    st.bar_chart(
        local_table.set_index("feature")["impact"].sort_values()
    )
except Exception as exc:
    st.warning(f"Individual explanation could not be calculated: {exc}")

st.divider()
st.subheader("Global feature importance")

target = st.selectbox(
    "Select the actual target column (optional)",
    ["-- No target column --"] + list(data.columns),
)

if target != "-- No target column --":
    labelled = data.dropna(subset=[target]).copy()
    X = labelled.drop(columns=[target])
    y = labelled[target]

    if X.empty:
        st.warning("No feature columns remain after selecting the target.")
    else:
        try:
            importance = explain_global_importance(
                model, X, y, n_repeats=5
            )
            st.dataframe(importance, use_container_width=True)
            st.bar_chart(
                importance.set_index("feature")["importance_mean"]
            )
            st.caption(
                "Permutation importance measures how much model score "
                "changes when a feature is shuffled. Negative values can "
                "occur and do not automatically mean a feature is harmful."
            )
        except Exception as exc:
            st.warning(
                "Global importance needs labelled data compatible with "
                f"the selected model. Details: {exc}"
            )
else:
    st.info(
        "Choose a target column to calculate global permutation importance. "
        "Individual explanations are available without target labels."
    )

st.caption(
    "Explanations are estimates of model behaviour, not causal conclusions. "
    "Review data quality and validation performance before making deployment decisions."
)

