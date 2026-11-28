# ⚡ Model Pulse — Production ML Monitoring & Governance Platform

[![Python](https://img.shields.io/badge/Python-3.14-blue.svg)](https://python.org)
[![Framework](https://img.shields.io/badge/Streamlit-1.35+-red.svg)](https://streamlit.io)
[![Machine Learning](https://img.shields.io/badge/scikit--learn-1.4+-orange.svg)](https://scikit-learn.org)
[![Tests](https://img.shields.io/badge/Tests-116%20Passed-brightgreen.svg)](https://pytest.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-teal.svg)](https://fastapi.tiangolo.com)
[![Render](https://img.shields.io/badge/Deploy-Render-black.svg?logo=render)](https://render.com)
[![License](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)

**Model Pulse** is an end-to-end MLOps platform for continuous machine learning model monitoring, statistical drift detection, data quality profiling, and evidence-based lifecycle governance.

Unlike toy projects that only train models in a notebook, Model Pulse solves the **real-world production problem**: models decaying in deployment due to silent covariate shift, concept drift, or corrupted data pipelines.

---

## 🌟 Core Capabilities

- **⚡ Production Model Monitoring**: Monitor registered Champion models or uploaded `.joblib`/`.pkl` artifacts against live production batches.
- **🛡️ Evidence-Based Decision Engine**: Never blindly retrains on bad data. Distinguishes between **Data Quality Issues**, **Harmless Statistical Drift**, and **True Performance Degradation**.
- **🔍 Statistically Rigorous Drift Detection**:
  - **Numerical Features**: Two-sample Kolmogorov-Smirnov (KS) tests with **Benjamini-Hochberg False Discovery Rate (FDR)** multi-testing correction and effect size gating.
  - **Categorical Features**: Total Variation Distance (TVD) between probability distributions.
- **📊 Supervised & Unsupervised Observability**:
  - **Labeled Batches**: Measures true ground-truth degradation (Accuracy, F1-Score, ROC-AUC, RMSE, MAE, R²).
  - **Unlabeled Batches**: Runs live model inference, monitors prediction distribution shift, feature drift, and schema integrity.
- **🏆 Model Registry with Champion/Challenger Gating**:
  - SQLite (WAL mode) versioned registry enforcing atomic promotion.
  - Automated tournament retraining: Challengers must pass an evidence metric gate to replace a Champion.
  - One-click **Rollback** to atomically restore previous Champions with audit event logging.
- **🚀 Production REST API & Inference Microservice**:
  - High-performance FastAPI service serving the active Champion model with single (`/api/predict`) and batch (`/api/predict/batch`) endpoints.
  - Embedded responsive HTML5 + Tailwind CSS **Customer Retention & Churn Portal** directly accessible at root (`/`).
  - Automated production inference logging to close the MLOps feedback loop.
- **☁️ 1-Click Render Cloud Deployment**:
  - Ready-to-deploy Infrastructure-as-Code (`render.yaml`) blueprint for 24/7 public hosting on Render's free tier.
- **🧹 Automated Storage Garbage Collection**: Built-in pruning engine that cleans unreferenced candidate files from disk, preventing artifact bloat.

---

## 🏗️ Architecture

```mermaid
flowchart TD
    subgraph Clients["End-User Clients & Cloud Deployment"]
        CP["🌐 Web Retention Portal<br/>GET / (HTML5 + Tailwind)"]
        SP["📊 Streamlit Client<br/>customer_portal.py"]
        EXT["🔗 External API Consumers<br/>cURL / Postman / SDKs"]
    end

    subgraph Service["Production Microservice (Render Cloud)"]
        API["⚡ FastAPI REST Engine<br/>api/main.py"]
        DOCS["📖 Swagger UI<br/>GET /docs"]
        HLTH["🩺 Health Probe<br/>GET /health"]
    end

    subgraph MLOps["Model Pulse Platform (Local / Dashboard)"]
        D["Main Dashboard<br/>⚡ Model Monitoring"]
        P6["Page 6<br/>Lifecycle & Retraining"]
        P2["Page 2<br/>History & Registry"]
        CORE["app/ Core Engines<br/>Drift · DQ · Evaluation"]
        REG[("Model Registry<br/>customer_churn_champion.joblib")]
        LOGS[("Live Inference Logs<br/>production_inference_logs.csv")]
    end

    CP & SP & EXT --> API
    API --> DOCS & HLTH
    API --> REG
    API -.->|Logs Live Traffic| LOGS
    LOGS -.->|Continuous Drift Monitoring| D
    D & P6 & P2 --> CORE
    CORE --> REG
```

---

## 🚀 Quick Start

### 1. Requirements & Setup
Ensure you have Python 3.10+ installed.

```powershell
# Clone the repository
git clone https://github.com/your-username/model-pulse.git
cd "Model Pulse"

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Production REST API & Web Portal
```powershell
uvicorn api.main:app --reload --port 8000
```
- Open **`http://localhost:8000`** for the **Customer Retention Web Portal**.
- Open **`http://localhost:8000/docs`** for the **Interactive Swagger API Documentation**.

### 3. Launch the Streamlit Monitoring Platform
```powershell
streamlit run dashboard.py
```
Open **`http://localhost:8501`** to access the Model Pulse MLOps Governance Dashboard.

### 4. (Optional) Launch the Standalone Client App
```powershell
streamlit run customer_portal.py --server.port 8502
```

---

## ☁️ Deploy to Render (Cloud Production)

Model Pulse includes a native **Render Blueprint** (`render.yaml`). Follow our [Render Cloud Deployment Guide](file:///docs/render_deployment.md) for 1-click cloud deployment:
1. Push this repository to GitHub.
2. In Render, select **New +** $\rightarrow$ **Blueprint** (or create a Web Service with Build: `pip install -r requirements.txt` and Start: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`).
3. Your live application is accessible immediately at `https://<service-name>.onrender.com`.

---

## 🎬 3-Minute Live Demo Walkthrough

Model Pulse comes pre-configured with a **Turnkey Demo Pack** (no file hunting needed):

1. **Demonstrate a Healthy Model (30s)**:
   - On the Main Dashboard, the default Champion (`CustomerChurnChampion v1.0.0`) is pre-selected.
   - Baseline: `Customer Churn Baseline (1,000 rows)`.
   - Production Batch: Select `Customer Churn (✅ Healthy Stable Batch)`.
   - Click **⚡ Monitor Model & Data** $\rightarrow$ Status: **`HEALTHY`**, Drift: **`STABLE`**, Action: **`NONE`**.
2. **Demonstrate Data Drift Detection (1m)**:
   - Switch Production Batch to `Customer Churn (🚨 Drifted Batch - Younger, Lower Credit)`.
   - Click **⚡ Monitor Model & Data** $\rightarrow$ Status: **`DEGRADED / INVESTIGATING`**, Drift: **`DETECTED`**, Action: **`TRIGGER_RETRAIN`**.
   - Open **Tab 2 (Feature Drift)** to see KS-test statistics and BH adjusted p-values flagging `age` and `credit_score`.
   - Open **Tab 4 (Feature Explorer)** to see the demographic shift histogram.
3. **Demonstrate Automated Retraining & Rollback (1m)**:
   - Open **Page 6 (Model Lifecycle Control)** from the sidebar.
   - Check *"I explicitly approve promotion..."* and click **Run evidence-based retraining**.
   - Watch candidate models compete in an automated benchmark tournament. The best model passes the metric gate and is promoted as Champion!
   - Demonstrate the **Rollback** button to show how any misbehaving model can be instantly reverted.

---

## 🧪 Testing & Validation

Model Pulse has 100% automated test coverage across adapters, statistical drift detection, data quality checks, retraining safeguards, and registry persistence:

```powershell
# Run the complete test suite
python -m pytest -q
# Output: 116 passed, 5 skipped (0 failures)
```

Run repeatable benchmarks across dataset sizes:
```powershell
python scripts/phase8_benchmark.py --sizes 100,500,2000
```

---

## 📁 Project Directory Structure

```text
Model Pulse/
├── api/                   # Production REST API & Inference Microservice
│   └── main.py            # FastAPI service + Embedded Customer Retention Portal
├── app/
│   ├── adapters/          # Universal ModelAdapter & SklearnAdapter
│   ├── core/              # Preprocessing & automated datetime extraction
│   ├── decision_engine/   # Evidence-based state machine
│   ├── evaluation/        # Classification & regression metric evaluators
│   ├── explainability/    # Local feature impacts & permutation importance
│   ├── monitoring/        # KS-test drift, alerts, data quality profiling
│   ├── persistence/       # SQLite WAL store & audit trail
│   ├── registry/          # Champion/Candidate versioning, deploy & rollback
│   └── training/          # Multi-candidate training & safe retraining
├── customer_portal.py     # Standalone Streamlit end-user client app
├── data/
│   ├── demo/              # Pre-loaded baseline & drifted production CSVs
│   ├── models/            # Pretrained Champion model artifacts (.joblib)
│   ├── model_pulse.db     # SQLite persistence database
│   └── production_inference_logs.csv # Live prediction audit log
├── docs/                  # Architecture & deployment specifications
│   ├── render_deployment.md  # Step-by-step Render Cloud deployment guide
│   └── deployment.md      # Docker & Compose deployment guide
├── pages/                 # Multi-page Streamlit views
│   ├── 2_Monitoring_History_and_Model_Registry.py
│   ├── 3_Model_Explainability_and_Deployment.py
│   ├── 4_Advanced_Monitoring_and_Alerts.py
│   ├── 5_Data_Quality_and_Reliability.py
│   └── 6_Model_Lifecycle_Control.py
├── scripts/               # Performance & latency benchmark scripts
├── tests/                 # Automated pytest suite (116 test cases)
├── dashboard.py           # Main production monitoring application
├── pyproject.toml         # Test discovery configuration
├── render.yaml            # Render Blueprint deployment configuration
└── requirements.txt       # Pinned production dependencies
```

---

## 🔮 Future Roadmap (Enterprise Scale)

- **PostgreSQL Distributed Store**: Multi-tenant database migration for high-concurrency enterprise deployments.
- **Real-Time Streaming**: Ingestion via Apache Kafka or AWS Kinesis for real-time per-prediction drift monitoring.
- **Embedding Drift for LLMs**: Cosine similarity drift tracking for high-dimensional vector spaces in GenAI applications.

---

## 📄 License
This project is licensed under the MIT License.
