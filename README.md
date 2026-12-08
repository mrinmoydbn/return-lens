# Return Lens

Milestone 1 builds an offline triage scorer for e-commerce return claims. It generates a synthetic INR warehouse with 4,000 claims, 1,200 accounts, 100 products, and linked customer, QC and courier evidence. The scorer marks claims for potential Stage 2 investigation.

## Run on Windows

Use 64-bit Python 3.11 or newer. The requirements file enforces wheel-only installation. Verified on Windows x64 with Python 3.14.6 and the LightGBM 4.7.0 Windows wheel.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe scripts\train_and_score.py
```

The CLI creates `data/returns.db` when needed, then trains and saves `scorer.joblib`, `metadata.json`, and `evaluation.json` in `artifacts/`. Use `--rebuild` to regenerate the seeded warehouse. `--db-path` and `--model-dir` override the defaults. Relative paths resolve from the project root. An optional root `.env` can set paths and escalation thresholds using `.env.example`. The GEMINI entries are reserved for a later milestone. Tests and the CLI run offline after dependency installation.

## Features and evaluation

- Training covers January 2025 through April 2026, validation covers May through July 2026, and the held-out test covers August through October 2026. The novel anomaly appears only in September and October 2026.
- The batch and online paths share one SQLite query. Timestamps are UTC at second precision. Focal measurements, including parcel weight, are assumed available at scoring time. History uses only strictly earlier records. Customer order history excludes the focal order. Link counts include distinct other accounts on earlier orders. The 90-day return rate compares return and order events in the same window, so it can exceed one when returns refer to older orders. Evidence and labels stay outside the features.
- LightGBM uses class weighting and a sigmoid fitted on validation margins. The five largest absolute native TreeSHAP contributions explain the raw model margin. The IsolationForest uses scaled training inputs. The training anomaly distribution's 5th and 95th percentiles anchor scores at 0 and 0.65, with linear interpolation and clipping to `[0, 1]`.
- Triage escalates at `fraud_probability >= 0.35` or `anomaly_score >= 0.65`. Both signals or a fraud probability of at least 0.70 yield high risk. A single escalation signal otherwise yields medium risk. Remaining claims are low risk and auto-approved at the default thresholds.
- The CLI reports PR-AUC as average precision, Brier score for the calibrated probabilities, precision among the highest-probability 10% of claims, recall at the supervised threshold, the hybrid auto-approve rate, and novel recall under each gate. It also prints three held-out examples with end-to-end scoring latency and TreeSHAP contributions.
