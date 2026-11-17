# Model Pulse ? Phase 8 Validation

## Purpose

Phase 8 adds end-to-end tests and repeatable performance benchmarks.

It does not automatically promote models or change monitoring decisions.

## Automated tests

Run:

```powershell
python -m pytest -q
```

The Phase 8 tests cover:

- Classification training and evaluation.
- Regression training and evaluation.
- Drift detection on changed feature data.
- Retraining safeguards.
- Candidate registration.

## Benchmark

Run the default benchmark:

```powershell
python .\scripts\phase8_benchmark.py
```

Run a larger benchmark:

```powershell
python .\scripts\phase8_benchmark.py --sizes 200,1000,3000
```

## Measurements

The benchmark records:

- Training wall-clock time.
- Evaluation wall-clock time.
- Drift detection wall-clock time.
- Candidate count and valid model artifacts.
- Python-traced memory allocations.

Python-traced memory does not represent total process RAM. Native allocations may not be fully captured.

## Reports

Generated files:

- `reports/phase8/benchmark_results.json`
- `reports/phase8/benchmark_summary.csv`

Benchmark model artifacts are created in temporary directories.

## Interpretation

Compare results only under similar hardware, dependency versions, dataset sizes, and system load.

Local benchmark success does not prove production deployment readiness. External hosting, concurrent-user load, Docker builds, and production database operations require separate validation.
