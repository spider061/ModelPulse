from pathlib import Path
import sys

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.monitoring.alerts import generate_history_alerts
from app.monitoring.health import build_health_history
from app.persistence.store import get_recent_runs


st.set_page_config(
    page_title="Advanced Monitoring | Model Pulse",
    page_icon="📡",
    layout="wide",
)

st.title("Advanced Monitoring & Alerts")
st.caption(
    "Review historical model health, detect warning conditions, and "
    "prioritise monitoring runs that need attention."
)

with st.sidebar:
    st.subheader("Monitoring settings")
    limit = st.slider("Historical runs to inspect", 10, 500, 100, 10)
    threshold = st.slider(
        "Performance-drop alert threshold",
        min_value=0.0,
        max_value=0.50,
        value=0.05,
        step=0.01,
        format="%.2f",
    )
    st.caption(
        "The threshold is applied to the stored performance_drop value. "
        "It does not change the decision engine's configured threshold."
    )

try:
    runs = get_recent_runs(limit=limit)
except Exception as exc:
    st.error(f"Could not retrieve monitoring history: {exc}")
    st.stop()

if not runs:
    st.info(
        "No monitoring history is available yet. Run an analysis on the "
        "main dashboard to create the first saved monitoring record."
    )
    st.stop()

try:
    history = build_health_history(
        runs, performance_drop_threshold=threshold
    )
    alerts = generate_history_alerts(
        runs, performance_drop_threshold=threshold
    )
except Exception as exc:
    st.error(f"Could not analyse monitoring history: {exc}")
    st.stop()

critical = sum(a["severity"] == "CRITICAL" for a in alerts)
warnings = sum(a["severity"] == "WARNING" for a in alerts)
info_count = sum(a["severity"] == "INFO" for a in alerts)
average_health = float(history["health_score"].mean())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Monitoring runs", len(history))
c2.metric("Average health score", f"{average_health:.1f}/100")
c3.metric("Critical alerts", critical)
c4.metric("Warnings", warnings)

st.divider()
st.subheader("Model health history")

if "timestamp" in history.columns and history["timestamp"].notna().any():
    chart_data = history.copy()
    chart_data["timestamp"] = pd.to_datetime(
        chart_data["timestamp"], errors="coerce"
    )
    chart_data = chart_data.dropna(subset=["timestamp"])
    if not chart_data.empty:
        chart_data = chart_data.sort_values("timestamp")
        st.line_chart(
            chart_data.set_index("timestamp")["health_score"],
            y_label="Health score",
        )
    else:
        st.info("Stored timestamps could not be interpreted as dates.")
else:
    st.info("No usable timestamps were found in the stored monitoring runs.")

st.dataframe(
    history,
    use_container_width=True,
    hide_index=True,
)

st.divider()
st.subheader("Alert centre")

if not alerts:
    st.success("No alert conditions were detected in the selected history.")
else:
    severity_filter = st.multiselect(
        "Filter alert severity",
        ["CRITICAL", "WARNING", "INFO"],
        default=["CRITICAL", "WARNING", "INFO"],
    )
    filtered = [a for a in alerts if a["severity"] in severity_filter]

    if not filtered:
        st.info("No alerts match the selected severity filters.")
    else:
        for alert in filtered:
            heading = (
                f"{alert['severity']} · {alert['title']} · "
                f"Run {alert['run_id']}"
            )
            if alert["severity"] == "CRITICAL":
                st.error(heading)
            elif alert["severity"] == "WARNING":
                st.warning(heading)
            else:
                st.info(heading)
            st.caption(alert["message"])
            if alert["timestamp"]:
                st.caption(f"Recorded: {alert['timestamp']}")

st.divider()
st.subheader("Health interpretation")
st.markdown(
    """
    - **85–100 — Healthy:** no major warning signals in the stored record.
    - **65–84 — Watch:** monitor the model and review drift evidence.
    - **40–64 — At risk:** investigate model behaviour and data changes.
    - **0–39 — Critical:** prioritise investigation before relying on outputs.

    The health score is a transparent heuristic for prioritisation, not a
    calibrated probability that a model is correct or safe.
    """
)

csv = history.to_csv(index=False).encode("utf-8")
st.download_button(
    "Download health history CSV",
    data=csv,
    file_name="model_pulse_health_history.csv",
    mime="text/csv",
)
