"""
app/seed.py - Cold-start self-seeding for Model Pulse.

On every fresh boot (empty registry), trains CustomerChurnChampion v1.0.0
from the bundled baseline CSV, saves the artifact to data/models/, registers
it, and promotes it as the active Champion.

Guarantees:
- Idempotent: runs only once per process (via st.cache_resource).
- Concurrency-safe: file lock prevents simultaneous boots from double-seeding.
- Finishes in under 30 seconds on typical free-tier hardware.
- Logs what it does; never raises - returns a status dict instead.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import joblib
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths (all relative to project root so they work on Windows + Linux/Render)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DATA_DIR", str(PROJECT_ROOT / "data")))

BASELINE_CSV = PROJECT_ROOT / "data" / "demo" / "customer_churn_reference_baseline.csv"
MODELS_DIR   = DATA_ROOT / "models"
SEED_LOCK    = DATA_ROOT / "seed.lock"
CHAMPION_PATH = MODELS_DIR / "customer_churn_champion.joblib"

CHAMPION_NAME    = "CustomerChurnChampion"
CHAMPION_VERSION = "v1.0.0"
TASK_TYPE        = "classification"
FEATURES         = ["age", "credit_score", "balance", "tenure", "is_active"]
TARGET           = "churn"


def _registry_has_champion(db_path=None) -> bool:
    """Return True if a classification Champion already exists in the DB."""
    try:
        from app.registry.model_registry import get_champion
        champ = get_champion(TASK_TYPE, db_path=db_path)
        return champ is not None
    except Exception:
        return False


def _train_and_save() -> Path:
    """Train GradientBoosting Champion on baseline CSV; return saved path."""
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.pipeline import Pipeline
    from app.core.preprocessing import build_preprocessor

    df = pd.read_csv(BASELINE_CSV)
    X = df[FEATURES]
    y = df[TARGET]

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(X)),
        ("model", GradientBoostingClassifier(
            n_estimators=100,
            max_depth=3,
            random_state=42,
        )),
    ])
    pipeline.fit(X, y)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, CHAMPION_PATH)
    logger.info("Seed: saved champion to %s", CHAMPION_PATH)
    return CHAMPION_PATH


def _register_and_promote(artifact_path: Path, db_path=None) -> str:
    """Register artifact as CANDIDATE then immediately promote to CHAMPION."""
    from sklearn.metrics import f1_score
    import joblib as jl

    from app.registry.model_registry import register_model, promote_model
    from app.persistence.store import initialize_database

    initialize_database(db_path)

    # Compute F1 on the full baseline for the registry metric value
    model = jl.load(artifact_path)
    df = pd.read_csv(BASELINE_CSV)
    preds = model.predict(df[FEATURES])
    f1 = float(f1_score(df[TARGET], preds, zero_division=0))

    model_id = register_model(
        model_name=CHAMPION_NAME,
        version=CHAMPION_VERSION,
        artifact_path=str(artifact_path),
        task_type=TASK_TYPE,
        metric_name="f1_score",
        metric_value=round(f1, 4),
        notes="Auto-seeded on cold start",
        db_path=db_path,
    )

    promote_model(model_id, db_path=db_path)
    logger.info("Seed: promoted %s %s (F1=%.4f) as Champion", CHAMPION_NAME, CHAMPION_VERSION, f1)
    return model_id


def run_seed(db_path=None) -> dict:
    """
    Public entry point called by dashboard.py via @st.cache_resource.

    Returns a dict with keys: status, message, duration_s.
    Never raises - catches all exceptions and returns status='ERROR'.
    """
    t0 = time.time()

    # Fast path: champion already registered (normal re-renders after first boot)
    if _registry_has_champion(db_path):
        return {"status": "ALREADY_SEEDED", "message": "Champion already in registry.", "duration_s": 0.0}

    # Use a file lock so concurrent Streamlit sessions don't double-seed
    try:
        from filelock import FileLock, Timeout
        DATA_ROOT.mkdir(parents=True, exist_ok=True)
        lock = FileLock(str(SEED_LOCK), timeout=60)
        with lock:
            # Re-check inside lock (another worker may have just seeded)
            if _registry_has_champion(db_path):
                return {"status": "ALREADY_SEEDED", "message": "Champion seeded by concurrent process.", "duration_s": round(time.time() - t0, 2)}

            artifact = _train_and_save()
            _register_and_promote(artifact, db_path)

    except Exception as exc:
        logger.error("Seed failed: %s", exc, exc_info=True)
        return {"status": "ERROR", "message": str(exc), "duration_s": round(time.time() - t0, 2)}

    return {
        "status": "SEEDED",
        "message": f"Trained and registered {CHAMPION_NAME} {CHAMPION_VERSION}.",
        "duration_s": round(time.time() - t0, 2),
    }
