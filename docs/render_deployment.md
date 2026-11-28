# ☁️ Live Cloud Deployment Guide: Render.com

This guide provides step-by-step instructions for deploying the **Model Pulse REST API & Customer Retention Portal** to **[Render](https://render.com)** as a free, 24/7 public cloud service.

---

## 🌟 What Gets Deployed?

By deploying `api/main.py`, Render hosts an all-in-one production service containing:
1. **Interactive Customer Retention Portal** at `https://<your-service>.onrender.com/` (modern HTML5 + Tailwind CSS web interface for business users).
2. **Production REST API** at `https://<your-service>.onrender.com/api/predict` and `/api/predict/batch`.
3. **Interactive Swagger API Documentation** at `https://<your-service>.onrender.com/docs`.
4. **Health Check Probe** at `https://<your-service>.onrender.com/health`.
5. **Continuous Observability Logging** that appends live predictions to the production inference log for drift monitoring.

All of this runs within Render's **Free Tier** (750 hours/month with free TLS/HTTPS certificates).

---

## 📋 Prerequisites

1. A [GitHub](https://github.com) account.
2. A [Render](https://render.com) account (free to sign up with GitHub or email).
3. Git installed on your computer.

---

## 🚀 Step 1: Push Project to GitHub

Make sure all changes (including the active champion model in `data/models/`, `api/`, and `render.yaml`) are committed and pushed to your GitHub repository:

```powershell
# Open terminal in the Model Pulse directory
git add .
git commit -m "feat: add production REST API, customer portal, and render deployment config"
git push origin main
```

> [!NOTE]
> Ensure `data/models/customer_churn_champion.joblib` is committed so the live Render instance has the trained ML model immediately available on boot.

---

## 🌐 Step 2: Deploy on Render

You can deploy using **Option A (Render Blueprint - Easiest)** or **Option B (Manual Web Service)**.

### Option A: 1-Click Blueprint (Recommended)
1. Log in to [dashboard.render.com](https://dashboard.render.com).
2. Click **New +** in the top-right corner and select **Blueprint**.
3. Connect your GitHub repository (`Model-Pulse` or your repository name).
4. Render will automatically detect `render.yaml`.
5. Click **Apply**.
6. Render will automatically provision the Python environment, install dependencies, and launch Uvicorn!

---

### Option B: Manual Web Service Setup
If you prefer setting up the service manually in the Render dashboard:

1. In the Render Dashboard, click **New +** $\rightarrow$ **Web Service**.
2. Select **Build and deploy from a Git repository** and connect your repository.
3. Configure the service settings:
   - **Name**: `model-pulse-api` (or any unique name you prefer)
   - **Region**: Choose the closest region (e.g., Oregon, Ohio, Frankfurt, Singapore)
   - **Branch**: `main`
   - **Root Directory**: *(Leave blank)*
   - **Runtime**: `Python 3`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`
   - **Instance Type**: **Free**
4. Under **Advanced Settings**:
   - **Health Check Path**: `/health`
   - **Auto-Deploy**: `Yes`
5. Click **Create Web Service**.

---

## ⏳ Step 3: Deployment Progress & Verification

Render will run your build:
1. Cloning repository.
2. Installing Python dependencies (`pandas`, `numpy`, `scikit-learn`, `fastapi`, `uvicorn`, etc.).
3. Starting Uvicorn on the assigned port.
4. Marking the service as **Live** 🟢.

Render will display your public URL:
```text
https://model-pulse-api.onrender.com
```

---

## 🎯 Step 4: Test Your Live Cloud Endpoints

Once deployed, visit your live URL in any browser or test it with `curl`:

### 1. Customer Retention Web Portal
Open `https://<your-service>.onrender.com/` in your browser.
- Adjust age, credit score, tenure, and balance.
- Click **⚡ Assess Churn Risk** to receive live AI probability, risk badges, and business retention action plans!

### 2. Interactive Swagger Docs
Open `https://<your-service>.onrender.com/docs` to test endpoints interactively.

### 3. Health Check
```powershell
curl https://<your-service>.onrender.com/health
```
**Expected Response:**
```json
{
  "status": "HEALTHY",
  "active_champion": "CustomerChurnChampion",
  "model_version": "v1.0.0",
  "task_type": "classification",
  "metric_name": "f1_score",
  "metric_value": 0.9798,
  "timestamp": "2026-11-23T08:00:00"
}
```

### 4. Live REST Inference
```powershell
curl -X POST "https://<your-service>.onrender.com/api/predict" ^
     -H "Content-Type: application/json" ^
     -d "{\"age\": 42.0, \"credit_score\": 580.0, \"balance\": 75000.0, \"tenure\": 2, \"is_active\": 0}"
```
**Expected Response:**
```json
{
  "churn_prediction": 1,
  "churn_label": "CHURN",
  "churn_probability": 0.88,
  "risk_level": "HIGH",
  "retention_recommendation": "Urgent: Assign senior account manager immediately. Offer fee waiver and loyalty rewards.",
  "model_name": "CustomerChurnChampion",
  "model_version": "v1.0.0"
}
```

---

## 💻 Step 5: Connecting External Clients & Streamlit

You can connect any client to your live cloud API.

### Connecting the Streamlit Customer Portal (`customer_portal.py`)
Run the standalone Streamlit portal locally or on a separate host:
```powershell
streamlit run customer_portal.py
```
In the left sidebar under **⚙️ API Configuration**, paste your Render URL:
```text
https://model-pulse-api.onrender.com
```
The status indicator will immediately turn green:
`🟢 Connected to API (CustomerChurnChampion v1.0.0)`.

---

## 💡 Render Free Tier Notes

- **Spin-down on Inactivity**: Free services on Render automatically spin down if no traffic is received for 15 minutes. The first request after spin-down may take ~30-50 seconds to wake up (cold start).
- **Keep-Alive (Optional)**: You can use a free pinging service like [UptimeRobot](https://uptimerobot.com) or [Cron-Job.org](https://cron-job.org) to ping `https://<your-service>.onrender.com/health` every 10 minutes to keep your service awake 24/7.
