# Model Pulse — Render Deployment Notes

## 1. How Cold-Start Self-Seeding Works
Render's free tier provides an ephemeral filesystem: any SQLite database (`data/model_pulse.db`) and trained model artifacts (`data/models/*.joblib`) are wiped whenever the service spins down after 15 minutes of inactivity or is restarted/redeployed.

To make the application 100% demo-ready with zero manual setup on cold boot:
1. When `dashboard.py` starts, `_ensure_self_seeded()` runs via Streamlit's `@st.cache_resource(show_spinner=False)`.
2. `app/seed.py` checks if an active Champion already exists in the database.
3. If not, it uses a cross-process file lock (`filelock.FileLock("data/seed.lock")`) to guarantee that concurrent browser sessions or workers do not double-train.
4. Inside the lock, it trains `CustomerChurnChampion v1.0.0` from the bundled reference baseline CSV (`data/demo/customer_churn_reference_baseline.csv`) using a deterministic pipeline (`GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)`).
5. It saves the artifact to `data/models/customer_churn_champion.joblib`, initializes the SQLite schema in Write-Ahead Logging (WAL) mode, registers the model, and promotes it as the active Champion (`metric_value = 0.7429`).
6. Seeding executes in **0.38 seconds** (well under the 30-second budget).

---

## 2. What Resets on Restart vs. What Persists
* **Resets on Spin-down/Restart**:
  - `data/model_pulse.db` (monitoring history, experiment runs, and tournament registrations).
  - Runtime candidate models generated in `data/models/candidate_*.joblib`.
  - On the next HTTP request, cold-start self-seeding automatically recreates the database and the champion in < 0.5s.
* **Persists in Git**:
  - Codebase (`app/`, `pages/`, `dashboard.py`).
  - Bundled demo CSV datasets in `data/demo/` (baseline, healthy batch, drifted batch).
  - Configuration (`render.yaml`, `.python-version`, `.streamlit/config.toml`).

---

## 3. Measured Performance & Resource Metrics
Measured on clean clone verification suite (`scripts/verify_deploy.py`):

| Check / Metric | Measured Result | Allowed Free Tier Ceiling | Margin |
| :--- | :--- | :--- | :--- |
| **Cold Boot Seeding** | **0.38 s** | 30.0 s | 98.7% headroom |
| **Peak Memory (RSS)** | **183.21 MB** | 400.0 MB (of 512 MB) | 216.8 MB headroom |
| **Retraining Latency** | **0.49 s** | 60.0 s | 99.2% headroom |
| **Page Verification** | **5 / 5 pages pass** | No exceptions | 100% |
| **Automated Tests** | **116 passed, 5 skipped** | No regressions | 100% pass rate |

---

## 4. Changes Made & Rationale

1. **Self-Seeding Startup (`app/seed.py`, `dashboard.py`, `pages/2_...`)**:
   - *Why*: Solves Render's ephemeral filesystem problem. Automatically rebuilds the database and registers the Champion on boot without requiring user interaction.
2. **Fixed Hardcoded Model Paths (`app/training/trainer.py`)**:
   - *Why*: Replaced relative string path `os.path.join("data", "models")` with resolved `_MODELS_DIR` derived from `PROJECT_ROOT` so paths work regardless of process working directory.
3. **Deployment Configuration (`render.yaml`, `.python-version`, `.streamlit/config.toml`)**:
   - *Why*: Configured Render Blueprint for Python 3.11 with headless Streamlit runtime, CORS disabled for cloud hosting, and `/_stcore/health` health checks.
4. **Clean File Encodings (Removed UTF-8 BOMs)**:
   - *Why*: Stripped `\xef\xbb\xbf` BOM markers from `.py` files to prevent `SyntaxError` when compiling on Linux.
5. **Ignored Ephemeral Database Files (`.gitignore`)**:
   - *Why*: Added `*.db-wal`, `*.db-shm`, and `*.lock` to `.gitignore` to prevent committing SQLite temporary transaction files.
6. **Headless Verification Suite (`scripts/verify_deploy.py`)**:
   - *Why*: Provides automated gate testing Checks A through G (Clean Boot, Healthy Batch, Drifted Batch, Retraining Tournament, Rollback, Page Loads, Memory & Latency).

---

## 5. Final Pytest Counts
* **Passed**: **116**
* **Skipped**: **5** (Docker static assertion tests skipped as intended)
* **Failures**: **0**
