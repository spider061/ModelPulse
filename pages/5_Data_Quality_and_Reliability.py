from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.monitoring.data_quality import inspect_dataset


st.set_page_config(
    page_title="Data Quality | Model Pulse",
    page_icon="🧪",
    layout="wide",
)

st.title("Data Quality & Reliability")
st.caption(
    "Inspect dataset health, identify schema problems, and catch "
    "potential data issues before model training or inference."
)

st.sidebar.subheader("Dataset source")
source = st.sidebar.radio(
    "Choose a source",
    ["Existing project CSV", "Upload CSV"],
)

data = None
reference = None

if source == "Existing project CSV":
    data_dir = ROOT / "data"
    csv_files = sorted(data_dir.rglob("*.csv")) if data_dir.exists() else []
    csv_files = [
        path for path in csv_files
        if not any(part.startswith(".") for part in path.parts)
    ]

    if not csv_files:
        st.info(
            "No CSV files were found in the project's data folder. "
            "You can use the upload option when uploads are available."
        )
        st.stop()

    selected = st.selectbox(
        "Select a project CSV",
        csv_files,
        format_func=lambda path: str(path.relative_to(ROOT)),
    )

    try:
        data = pd.read_csv(selected)
    except Exception as exc:
        st.error(f"Could not read the selected CSV: {exc}")
        st.stop()

    reference_options = ["-- No reference dataset --"] + [
        str(path) for path in csv_files if path != selected
    ]
    reference_choice = st.selectbox(
        "Optional reference CSV for schema comparison",
        reference_options,
    )
    if reference_choice != "-- No reference dataset --":
        try:
            reference = pd.read_csv(reference_choice)
        except Exception as exc:
            st.error(f"Could not read reference CSV: {exc}")
            st.stop()

else:
    uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded is None:
        st.info("Upload a CSV file to start data-quality inspection.")
        st.stop()

    try:
        data = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Could not read uploaded CSV: {exc}")
        st.stop()

    reference_file = st.file_uploader(
        "Optional reference CSV",
        type=["csv"],
        key="reference_csv",
    )
    if reference_file is not None:
        try:
            reference = pd.read_csv(reference_file)
        except Exception as exc:
            st.error(f"Could not read reference CSV: {exc}")
            st.stop()

if data is None or data.empty:
    st.error("The selected dataset is empty.")
    st.stop()

try:
    result = inspect_dataset(data, reference=reference)
except Exception as exc:
    st.error(f"Data-quality inspection failed: {exc}")
    st.stop()

score = result["quality_score"]

st.subheader("Dataset quality score")
a, b, c, d = st.columns(4)
a.metric("Quality score", f"{score['score']:.1f}/100")
b.metric("Rows", f"{result['profile']['row_count']:,}")
c.metric("Features", result["profile"]["column_count"])
d.metric("Issues", len(result["issues"]))

if score["score"] >= 90:
    st.success(f"Data quality: {score['label']}")
elif score["score"] >= 75:
    st.info(f"Data quality: {score['label']}")
elif score["score"] >= 50:
    st.warning(f"Data quality: {score['label']}")
else:
    st.error(f"Data quality: {score['label']}")

st.caption(
    "The quality score is a transparent heuristic for prioritisation. "
    "It is not a statistical guarantee that data is suitable for a model."
)

st.divider()
st.subheader("Missing values and duplicates")
p = result["profile"]
a, b, c = st.columns(3)
a.metric("Missing cells", f"{p['total_missing']:,}")
b.metric("Missing data", f"{p['missing_pct']:.2f}%")
c.metric("Duplicate rows", f"{p['duplicate_rows']:,}")

column_table = pd.DataFrame(p["columns"])
st.dataframe(column_table, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Validation findings")

if not result["issues"]:
    st.success("No configured data-quality issues were detected.")
else:
    findings = pd.DataFrame(result["issues"])
    st.dataframe(findings, use_container_width=True, hide_index=True)

st.divider()
st.subheader("Reference schema comparison")

if result["schema"] is None:
    st.info("Select a reference CSV to compare feature names, data types and categories.")
else:
    schema = result["schema"]
    x1, x2, x3 = st.columns(3)
    x1.metric("Missing features", len(schema["missing_columns"]))
    x2.metric("Extra features", len(schema["extra_columns"]))
    x3.metric("Data type changes", len(schema["dtype_changes"]))

    if schema["schema_matches"]:
        st.success("Feature names and data types match the reference.")
    else:
        st.warning("The current dataset schema differs from the reference.")

    if schema["unseen_categories"]:
        st.write("Previously unseen categorical values")
        st.dataframe(
            pd.DataFrame(schema["unseen_categories"]),
            use_container_width=True,
            hide_index=True,
        )

st.divider()
st.subheader("Dataset preview")
st.dataframe(data.head(20), use_container_width=True)

report = pd.DataFrame(result["issues"]).to_csv(index=False).encode("utf-8")
st.download_button(
    "Download validation findings CSV",
    data=report,
    file_name="model_pulse_data_quality_findings.csv",
    mime="text/csv",
)
