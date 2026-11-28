"""
Customer Churn & Retention Portal - End-User Client Application
Connects to the Model Pulse REST API (Local or Render Cloud Deployment)
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="Customer Retention Portal",
    page_icon="🏦",
    layout="wide",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
    .stApp {
        background: #090e17;
        color: #f1f5f9;
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    .metric-card {
        background: #111a28;
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 20px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Sidebar - API Endpoint Configuration
with st.sidebar:
    st.markdown("### ⚙️ API Configuration")
    api_url = st.text_input(
        "Model Pulse REST API URL",
        value="http://127.0.0.1:8000",
        help="Paste your live Render URL here (e.g., https://model-pulse-api.onrender.com) or use localhost for local testing.",
    )

    # Health check probe
    try:
        health_resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=3)
        if health_resp.status_code == 200:
            h_data = health_resp.json()
            st.success(f"🟢 Connected to API\n\nChampion: **{h_data.get('active_champion')}** ({h_data.get('model_version')})")
        else:
            st.warning(f"API returned status {health_resp.status_code}")
    except Exception:
        st.error("🔴 API Offline or unreachable. Start the backend with: `uvicorn api.main:app --reload`")

    st.divider()
    st.caption("Customer Risk Portal · Powered by Model Pulse")

# Header
st.title("🏦 Customer Retention & Churn Risk Portal")
st.caption("Live decision support client powered by the Model Pulse Champion Model via REST API.")

tab_single, tab_batch = st.tabs(["👤 Single Customer Assessment", "📂 Batch Customer Upload"])

# TAB 1: Single Customer Assessment
with tab_single:
    col_input, col_result = st.columns([1.2, 1])

    with col_input:
        st.subheader("Customer Parameters")
        c1, c2 = st.columns(2)
        with c1:
            age = st.slider("Customer Age", 18, 90, 38)
            credit_score = st.slider("Credit Score", 300, 850, 650)
            tenure = st.slider("Tenure (Years with Bank)", 0, 15, 3)
        with c2:
            balance = st.number_input("Account Balance ($)", min_value=0.0, max_value=500000.0, value=55000.0, step=1000.0)
            is_active = st.selectbox("Activity Status", options=[1, 0], format_func=lambda x: "Active Member" if x == 1 else "Inactive Member")

        predict_btn = st.button("⚡ Assess Churn Risk", type="primary", use_container_width=True)

    with col_result:
        st.subheader("Risk & Retention Output")
        if predict_btn:
            payload = {
                "age": float(age),
                "credit_score": float(credit_score),
                "balance": float(balance),
                "tenure": int(tenure),
                "is_active": int(is_active),
            }

            try:
                with st.spinner("Calling Model Pulse REST API..."):
                    res = requests.post(f"{api_url.rstrip('/')}/api/predict", json=payload, timeout=5)
                    if res.status_code == 200:
                        data = res.json()
                        prob = data["churn_probability"]
                        risk = data["risk_level"]
                        rec = data["retention_recommendation"]

                        # Color indicator
                        color = "#f43f5e" if risk == "HIGH" else ("#f59e0b" if risk == "MEDIUM" else "#10b981")

                        st.markdown(
                            f"""
                            <div class="metric-card" style="border-left: 4px solid {color};">
                                <div style="font-size: 0.8rem; text-transform: uppercase; color: #94a3b8; font-weight: 700;">Risk Classification</div>
                                <div style="font-size: 1.8rem; font-weight: 800; color: {color}; margin: 4px 0;">{risk} RISK ({prob*100:.1f}%)</div>
                                <div style="font-size: 0.9rem; color: #cbd5e1; margin-top: 10px;"><b>Action Plan:</b> {rec}</div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )

                        # Gauge chart
                        fig = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=prob * 100,
                            number={"suffix": "%"},
                            title={"text": "Churn Probability Meter", "font": {"size": 16, "color": "#cbd5e1"}},
                            gauge={
                                "axis": {"range": [0, 100], "tickcolor": "#64748b"},
                                "bar": {"color": color},
                                "steps": [
                                    {"range": [0, 35], "color": "rgba(16, 185, 129, 0.2)"},
                                    {"range": [35, 65], "color": "rgba(245, 158, 11, 0.2)"},
                                    {"range": [65, 100], "color": "rgba(244, 63, 94, 0.2)"},
                                ],
                            }
                        ))
                        fig.update_layout(height=260, margin=dict(l=20, r=20, t=40, b=20), paper_bgcolor="rgba(0,0,0,0)", font_color="#cbd5e1")
                        st.plotly_chart(fig, use_container_width=True)

                    else:
                        st.error(f"API Error ({res.status_code}): {res.text}")
            except Exception as e:
                st.error(f"Connection failed: {e}")
        else:
            st.info("Adjust the customer parameters and click 'Assess Churn Risk' to receive live AI decision guidance.")

# TAB 2: Batch Assessment
with tab_batch:
    st.subheader("Batch Customer Risk Assessment")
    st.caption("Upload a CSV with columns: `age`, `credit_score`, `balance`, `tenure`, `is_active`")

    uploaded = st.file_uploader("Upload Batch CSV", type=["csv"], key="batch_uploader")
    if uploaded is not None:
        try:
            df_in = pd.read_csv(uploaded)
            st.write(f"Loaded {len(df_in):,} records. Preview:")
            st.dataframe(df_in.head(5), use_container_width=True)

            required_cols = {"age", "credit_score", "balance", "tenure", "is_active"}
            if not required_cols.issubset(set(df_in.columns)):
                st.error(f"Missing required columns: {required_cols - set(df_in.columns)}")
            else:
                if st.button("🚀 Run Batch Assessment via API", type="primary"):
                    with st.spinner("Processing batch on Model Pulse API..."):
                        records = df_in[list(required_cols)].to_dict(orient="records")
                        resp = requests.post(f"{api_url.rstrip('/')}/api/predict/batch", json={"customers": records}, timeout=20)
                        if resp.status_code == 200:
                            b_data = resp.json()
                            preds = b_data["predictions"]

                            st.success(f"Batch processed! Total: {b_data['total_customers']} | Predicted Churners: {b_data['predicted_churners']} ({b_data['churn_rate']*100:.1f}%)")

                            res_df = pd.DataFrame([
                                {
                                    "Prediction": "CHURN" if p["churn_prediction"] == 1 else "RETAINED",
                                    "Probability": f"{p['churn_probability']*100:.1f}%",
                                    "Risk Level": p["risk_level"],
                                    "Action": p["retention_recommendation"]
                                }
                                for p in preds
                            ])
                            st.dataframe(pd.concat([df_in.reset_index(drop=True), res_df], axis=1), use_container_width=True)
                        else:
                            st.error(f"API error: {resp.text}")
        except Exception as e:
            st.error(f"Error reading file: {e}")
