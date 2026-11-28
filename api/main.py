"""
Model Pulse - Production REST API & Inference Microservice
Serves predictions from the active Champion model and logs live inference events.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.registry.model_registry import get_champion
from app.registry.deployment import load_champion_model, load_registered_model, predict_with_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / "data" / "production_inference_logs.csv"

app = FastAPI(
    title="Model Pulse ⚡ Inference API",
    description="Production REST API serving the active Champion model with live observability logging.",
    version="2.0.0",
)

# Enable CORS for external frontends and deployments
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# PYDANTIC SCHEMAS
# ============================================================

class CustomerFeatures(BaseModel):
    age: float = Field(..., ge=18, le=100, description="Customer age in years", example=35.0)
    credit_score: float = Field(..., ge=300, le=850, description="Credit score (300-850)", example=650.0)
    balance: float = Field(..., ge=0.0, description="Current account balance", example=52000.0)
    tenure: int = Field(..., ge=0, le=20, description="Years with company", example=4)
    is_active: int = Field(..., ge=0, le=1, description="1 if active member, 0 otherwise", example=1)


class PredictionResult(BaseModel):
    churn_prediction: int
    churn_label: str
    churn_probability: float
    risk_level: str
    retention_recommendation: str
    model_name: str
    model_version: str
    timestamp: str


class BatchPredictionRequest(BaseModel):
    customers: List[CustomerFeatures]


class BatchPredictionResult(BaseModel):
    total_customers: int
    predicted_churners: int
    churn_rate: float
    predictions: List[PredictionResult]


class SystemHealth(BaseModel):
    status: str
    active_champion: str
    model_version: str
    task_type: str
    metric_name: Optional[str] = None
    metric_value: Optional[float] = None
    timestamp: str


# ============================================================
# MODEL LOADER
# ============================================================

def get_active_model() -> tuple[Any, dict]:
    """Retrieve the active classification Champion model."""
    try:
        model, metadata = load_champion_model("classification")
        return model, metadata
    except Exception:
        # Fallback to direct file loading if registry lookup fails
        model_path = PROJECT_ROOT / "data" / "models" / "customer_churn_champion.joblib"
        if not model_path.is_file():
            raise HTTPException(
                status_code=503,
                detail="Active champion model artifact not found in data/models."
            )
        loaded = joblib.load(model_path)
        metadata = {
            "model_name": "CustomerChurnChampion",
            "version": "v1.0.0",
            "task_type": "classification",
            "metric_name": "f1_score",
            "metric_value": 0.9798,
        }
        return loaded, metadata


def log_inference(data_dict: dict, prediction: int, probability: float):
    """Log live production inference events to enable downstream drift monitoring."""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "timestamp": datetime.now().isoformat(),
            **data_dict,
            "prediction": prediction,
            "probability": round(probability, 4),
        }
        df_new = pd.DataFrame([record])
        if not LOG_PATH.is_file():
            df_new.to_csv(LOG_PATH, index=False)
        else:
            df_new.to_csv(LOG_PATH, mode="a", header=False, index=False)
    except Exception:
        pass  # Never fail prediction if logging fails


def compute_recommendation(risk: str, customer: CustomerFeatures) -> str:
    """Generate business retention recommendation based on risk profile."""
    if risk == "HIGH":
        if customer.is_active == 0 and customer.balance > 40000:
            return "Urgent: Assign senior account manager immediately. Offer fee waiver and loyalty rewards."
        elif customer.credit_score < 600:
            return "High Risk: Offer credit-building assistance and flexible transaction perks."
        return "Priority outreach: Schedule customer retention consultation within 48 hours."
    elif risk == "MEDIUM":
        if customer.is_active == 0:
            return "Moderate: Trigger automated re-engagement email sequence with product discount."
        return "Stable with caution: Include in monthly customer satisfaction review."
    return "Low Risk: Customer is healthy. Eligible for premium upselling and credit line expansion."


# ============================================================
# REST API ENDPOINTS
# ============================================================

@app.get("/health", response_model=SystemHealth, tags=["System"])
def health_check():
    """Health probe verifying model availability and system status."""
    _, metadata = get_active_model()
    return SystemHealth(
        status="HEALTHY",
        active_champion=metadata.get("model_name", "Unknown"),
        model_version=metadata.get("version", "Unknown"),
        task_type=metadata.get("task_type", "classification"),
        metric_name=metadata.get("metric_name"),
        metric_value=metadata.get("metric_value"),
        timestamp=datetime.now().isoformat(),
    )


@app.post("/api/predict", response_model=PredictionResult, tags=["Inference"])
def predict_single(customer: CustomerFeatures):
    """
    Run churn prediction on a single customer profile.
    Automatically logs live inference for Model Pulse drift monitoring.
    """
    model, metadata = get_active_model()
    
    # Prepare input DataFrame with exact expected feature names
    df = pd.DataFrame([{
        "age": customer.age,
        "credit_score": customer.credit_score,
        "balance": customer.balance,
        "tenure": customer.tenure,
        "is_active": customer.is_active,
    }])

    try:
        preds = model.predict(df)
        pred_int = int(preds[0])

        prob_float = 0.5
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(df)
            prob_float = float(probs[0][1]) if probs.shape[1] > 1 else float(probs[0][0])
        else:
            prob_float = 1.0 if pred_int == 1 else 0.0

        if prob_float >= 0.65:
            risk = "HIGH"
        elif prob_float >= 0.35:
            risk = "MEDIUM"
        else:
            risk = "LOW"

        recommendation = compute_recommendation(risk, customer)
        log_inference(customer.dict(), pred_int, prob_float)

        return PredictionResult(
            churn_prediction=pred_int,
            churn_label="Churn Risk" if pred_int == 1 else "Retained",
            churn_probability=round(prob_float, 4),
            risk_level=risk,
            retention_recommendation=recommendation,
            model_name=metadata.get("model_name", "Champion"),
            model_version=metadata.get("version", "v1.0.0"),
            timestamp=datetime.now().isoformat(),
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference computation error: {exc}")


@app.post("/api/predict/batch", response_model=BatchPredictionResult, tags=["Inference"])
def predict_batch(batch: BatchPredictionRequest):
    """Run batch churn inference on a collection of customer records."""
    model, metadata = get_active_model()
    records = [c.dict() for c in batch.customers]
    df = pd.DataFrame(records)

    try:
        preds = model.predict(df)
        probs = model.predict_proba(df)[:, 1] if hasattr(model, "predict_proba") else [1.0 if p == 1 else 0.0 for p in preds]

        results = []
        churn_count = 0

        for i, customer in enumerate(batch.customers):
            pred_int = int(preds[i])
            prob_float = float(probs[i])
            if pred_int == 1:
                churn_count += 1

            risk = "HIGH" if prob_float >= 0.65 else ("MEDIUM" if prob_float >= 0.35 else "LOW")
            rec = compute_recommendation(risk, customer)
            log_inference(customer.dict(), pred_int, prob_float)

            results.append(PredictionResult(
                churn_prediction=pred_int,
                churn_label="Churn Risk" if pred_int == 1 else "Retained",
                churn_probability=round(prob_float, 4),
                risk_level=risk,
                retention_recommendation=rec,
                model_name=metadata.get("model_name", "Champion"),
                model_version=metadata.get("version", "v1.0.0"),
                timestamp=datetime.now().isoformat(),
            ))

        return BatchPredictionResult(
            total_customers=len(results),
            predicted_churners=churn_count,
            churn_rate=round(churn_count / max(len(results), 1), 4),
            predictions=results,
        )

    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch inference failed: {exc}")


# ============================================================
# LIVE END-USER APPLICATION UI (SERVED DIRECTLY AT ROOT /)
# ============================================================

@app.get("/", response_class=HTMLResponse, tags=["End-User Portal"])
def client_portal():
    """Serves the standalone, responsive Customer Churn Risk & Retention Portal."""
    html_content = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Customer Churn Predictor & Retention Portal</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <link href="https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap" rel="stylesheet">
    <style>
        body { font-family: 'Plus Jakarta Sans', sans-serif; }
    </style>
</head>
<body class="bg-slate-950 text-slate-100 min-h-screen">
    <!-- Navbar -->
    <header class="border-b border-slate-800 bg-slate-900/60 backdrop-blur-md sticky top-0 z-50">
        <div class="max-w-6xl mx-auto px-6 h-16 flex items-center justify-between">
            <div class="flex items-center space-x-3">
                <span class="text-2xl">⚡</span>
                <span class="font-extrabold text-xl tracking-tight bg-gradient-to-r from-cyan-400 to-blue-500 bg-clip-text text-transparent">Model Pulse Client App</span>
                <span class="text-xs font-semibold px-2.5 py-1 rounded-full bg-cyan-950 text-cyan-400 border border-cyan-800/50">Live API</span>
            </div>
            <div class="flex items-center space-x-4">
                <a href="/docs" target="_blank" class="text-xs font-medium text-slate-400 hover:text-cyan-400 transition-colors">API Docs (Swagger) &rarr;</a>
                <span id="api-status-badge" class="flex items-center space-x-1.5 text-xs font-medium text-emerald-400 bg-emerald-950/70 border border-emerald-800 px-3 py-1 rounded-full">
                    <span class="w-2 h-2 rounded-full bg-emerald-400 animate-pulse"></span>
                    <span>API Connected</span>
                </span>
            </div>
        </div>
    </header>

    <!-- Main Container -->
    <main class="max-w-6xl mx-auto px-6 py-10">
        <div class="text-center max-w-2xl mx-auto mb-10">
            <h1 class="text-3xl sm:text-4xl font-extrabold text-white tracking-tight mb-3">Customer Retention & Risk Portal</h1>
            <p class="text-slate-400 text-sm sm:text-base leading-relaxed">
                Powered by the <span class="text-cyan-400 font-semibold">Model Pulse Champion Model</span>. Enter customer profile parameters to compute live churn probability and actionable AI retention guidance.
            </p>
        </div>

        <div class="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
            <!-- Left Form Card -->
            <div class="lg:col-span-7 bg-slate-900 border border-slate-800 rounded-2xl p-6 sm:p-8 shadow-xl">
                <h2 class="text-lg font-bold text-white mb-6 flex items-center space-x-2">
                    <span>👤 Customer Profile Parameters</span>
                </h2>

                <form id="churn-form" class="space-y-5">
                    <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div>
                            <label class="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">Age (years)</label>
                            <input type="number" id="age" min="18" max="100" value="38" required
                                class="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-white focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500 transition-all text-sm font-medium">
                        </div>

                        <div>
                            <label class="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">Credit Score (300-850)</label>
                            <input type="number" id="credit_score" min="300" max="850" value="650" required
                                class="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-white focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500 transition-all text-sm font-medium">
                        </div>
                    </div>

                    <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
                        <div>
                            <label class="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">Account Balance ($)</label>
                            <input type="number" id="balance" min="0" step="100" value="55000" required
                                class="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-white focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500 transition-all text-sm font-medium">
                        </div>

                        <div>
                            <label class="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">Tenure (years with company)</label>
                            <input type="number" id="tenure" min="0" max="20" value="4" required
                                class="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-white focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500 transition-all text-sm font-medium">
                        </div>
                    </div>

                    <div>
                        <label class="block text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">Member Activity Status</label>
                        <select id="is_active" class="w-full bg-slate-950 border border-slate-800 rounded-xl px-4 py-2.5 text-white focus:outline-none focus:border-cyan-500 focus:ring-1 focus:ring-cyan-500 transition-all text-sm font-medium">
                            <option value="1">Active Member (Engaged in past 30 days)</option>
                            <option value="0">Inactive Member (No recent activity)</option>
                        </select>
                    </div>

                    <button type="submit" id="submit-btn" class="w-full mt-2 bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 font-bold py-3.5 px-6 rounded-xl transition-all shadow-lg shadow-cyan-500/20 flex items-center justify-center space-x-2">
                        <span>⚡ Run Live API Prediction</span>
                    </button>
                </form>
            </div>

            <!-- Right Result Card -->
            <div class="lg:col-span-5 space-y-6">
                <div id="result-placeholder" class="bg-slate-900 border border-dashed border-slate-800 rounded-2xl p-10 text-center">
                    <div class="text-4xl mb-3">🔮</div>
                    <h3 class="text-base font-bold text-slate-300">Awaiting Prediction</h3>
                    <p class="text-xs text-slate-500 mt-1">Adjust customer parameters and click Run Live Prediction to inspect risk probability.</p>
                </div>

                <div id="result-card" class="hidden bg-slate-900 border border-slate-800 rounded-2xl p-6 sm:p-8 shadow-xl space-y-6">
                    <div class="flex items-center justify-between">
                        <span class="text-xs font-bold uppercase tracking-wider text-slate-400">Churn Risk Assessment</span>
                        <span id="risk-badge" class="text-xs font-extrabold uppercase px-3 py-1 rounded-full border"></span>
                    </div>

                    <!-- Gauge / Probability bar -->
                    <div>
                        <div class="flex items-baseline justify-between mb-2">
                            <span class="text-3xl font-extrabold text-white" id="prob-text">--%</span>
                            <span class="text-xs font-medium text-slate-400">Churn Probability</span>
                        </div>
                        <div class="w-full h-3 bg-slate-950 rounded-full overflow-hidden p-0.5 border border-slate-800">
                            <div id="prob-bar" class="h-full rounded-full transition-all duration-700 ease-out" style="width: 0%;"></div>
                        </div>
                    </div>

                    <!-- Recommendation Box -->
                    <div class="bg-slate-950 border border-slate-800/80 rounded-xl p-4">
                        <div class="text-xs font-bold text-cyan-400 uppercase tracking-wider mb-1 flex items-center space-x-1.5">
                            <span>💡 Retention Action Advisory</span>
                        </div>
                        <p id="recommendation-text" class="text-xs text-slate-300 leading-relaxed"></p>
                    </div>

                    <!-- Metadata -->
                    <div class="border-t border-slate-800 pt-4 flex items-center justify-between text-[11px] text-slate-500">
                        <span>Model: <strong id="model-name-text" class="text-slate-400"></strong></span>
                        <span id="timestamp-text"></span>
                    </div>
                </div>

                <!-- Info Box -->
                <div class="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-5 text-xs text-slate-400 space-y-2">
                    <div class="font-bold text-slate-300">🔗 Live MLOps Observability Loop</div>
                    <p class="leading-relaxed">Every prediction run through this portal is automatically logged to <code class="text-cyan-400 font-mono text-[11px]">data/production_inference_logs.csv</code>, allowing Model Pulse to continuously monitor this live application for real-world feature drift.</p>
                </div>
            </div>
        </div>
    </main>

    <script>
        const form = document.getElementById('churn-form');
        const submitBtn = document.getElementById('submit-btn');
        const placeholder = document.getElementById('result-placeholder');
        const resultCard = document.getElementById('result-card');
        const probText = document.getElementById('prob-text');
        const probBar = document.getElementById('prob-bar');
        const riskBadge = document.getElementById('risk-badge');
        const recText = document.getElementById('recommendation-text');
        const modelNameText = document.getElementById('model-name-text');
        const timestampText = document.getElementById('timestamp-text');

        form.addEventListener('submit', async (e) => {
            e.preventDefault();
            submitBtn.disabled = true;
            submitBtn.innerHTML = `<span>⏳ Calling Inference API...</span>`;

            const payload = {
                age: parseFloat(document.getElementById('age').value),
                credit_score: parseFloat(document.getElementById('credit_score').value),
                balance: parseFloat(document.getElementById('balance').value),
                tenure: parseInt(document.getElementById('tenure').value),
                is_active: parseInt(document.getElementById('is_active').value)
            };

            try {
                const res = await fetch('/api/predict', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });

                if (!res.ok) throw new Error('API server returned error status ' + res.status);
                const data = await res.json();

                const pct = Math.round(data.churn_probability * 100);
                probText.textContent = `${pct}%`;
                probBar.style.width = `${pct}%`;

                if (data.risk_level === 'HIGH') {
                    probBar.className = 'h-full rounded-full transition-all duration-700 bg-rose-500';
                    riskBadge.className = 'text-xs font-extrabold uppercase px-3 py-1 rounded-full border bg-rose-950/70 text-rose-400 border-rose-800';
                    riskBadge.textContent = 'HIGH RISK (CHURN)';
                } else if (data.risk_level === 'MEDIUM') {
                    probBar.className = 'h-full rounded-full transition-all duration-700 bg-amber-500';
                    riskBadge.className = 'text-xs font-extrabold uppercase px-3 py-1 rounded-full border bg-amber-950/70 text-amber-400 border-amber-800';
                    riskBadge.textContent = 'MEDIUM RISK';
                } else {
                    probBar.className = 'h-full rounded-full transition-all duration-700 bg-emerald-500';
                    riskBadge.className = 'text-xs font-extrabold uppercase px-3 py-1 rounded-full border bg-emerald-950/70 text-emerald-400 border-emerald-800';
                    riskBadge.textContent = 'LOW RISK (RETAINED)';
                }

                recText.textContent = data.retention_recommendation;
                modelNameText.textContent = `${data.model_name} (${data.model_version})`;
                timestampText.textContent = new Date().toLocaleTimeString();

                placeholder.classList.add('hidden');
                resultCard.classList.remove('hidden');

            } catch (err) {
                alert('Inference error: ' + err.message);
            } finally {
                submitBtn.disabled = false;
                submitBtn.innerHTML = `<span>⚡ Run Live API Prediction</span>`;
            }
        });
    </script>
</body>
</html>
    """
    return HTMLResponse(content=html_content)
