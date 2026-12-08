# Return Lens

Return Lens triages e-commerce return claims. Stage 1 scores a synthetic INR warehouse with 4,000 claims, 1,200 accounts, and 100 products. Stage 2 investigates escalated claims with Gemini and checks the resulting briefs before saving them for analyst review. The FastAPI backend serves the held-out queue and case history.

## Run on Windows

Use 64-bit Python 3.11 or newer. The requirements file enforces wheel-only installation. Verified on Windows x64 with Python 3.14.6 and the LightGBM 4.7.0 Windows wheel.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe scripts\train_and_score.py
```

The CLI creates `data/returns.db` when needed, then trains and saves `scorer.joblib`, `metadata.json`, and `evaluation.json` in `artifacts/`. Use `--rebuild` to regenerate the seeded warehouse. `--db-path` and `--model-dir` override the defaults. Relative paths resolve from the project root. The CLI and pytest run offline after dependency installation.

## Run the FastAPI backend

From the repository root, create `.env` if needed. For a live Gemini check, set `GEMINI_API_KEY` in that file and use `INVESTIGATOR_MODE=gemini`. For a fully offline server demo, set `INVESTIGATOR_MODE=mock`.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m uvicorn return_lens.api:app --app-dir src --env-file .env --host 127.0.0.1 --port 8000
```

Use a second PowerShell terminal to check the server and try the three seeded held-out claims.

```powershell
$base = 'http://127.0.0.1:8000'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/queue?risk_tier=high&limit=5&offset=0" | ConvertTo-Json -Depth 8
foreach ($claimId in 'R03455', 'R03457', 'R03705') {
    Invoke-RestMethod -Method Post -Uri "$base/triage/$claimId" -ContentType 'application/json' -Body '{"force_llm":false}' |
        ConvertTo-Json -Depth 12
}
Invoke-RestMethod "$base/cases?limit=3" | ConvertTo-Json -Depth 12
Invoke-RestMethod "$base/cases/R03457" | ConvertTo-Json -Depth 12
```

- `R03455` auto-approves with no Gemini call and zero LLM cost. `R03457` is a high-risk non-delivery ring example. `R03705` escalates on anomaly score alone. Send `{"force_llm":true}` to investigate a claim that would otherwise bypass Stage 2.
- `/health` reports readiness of the warehouse, case database, and ML artifacts, plus the configured investigator model and the thresholds saved in the scorer. Retrain to change the Stage 1 thresholds in the artifacts. The queue lists claims from August 2026 onward, newest first, with optional `risk_tier`, `limit`, and `offset` filters.
- Each triage run appends a case to `storage/cases.db`. `GET /cases/{claim_id}` returns the latest run for that claim. `POST /cases/{claim_id}/decision` accepts `{"decision":"request_evidence","analyst_note":"Verify handoff records."}` and records the latest analyst decision separately from the recommendation on that run.
- Escalated claims pass a structured claim summary, Stage 1 scores and five TreeSHAP drivers, three evidence records, and six policy rules to the investigator. The guardrail checks citation IDs, requires a physical or delivery contradiction for denials, protects VIP claims with QC-confirmed factory defects, and replaces accusatory customer messages. Text-based checks recognize affirmative warehouse findings such as the seeded QC and courier notes.
- A missing Gemini key or failed investigation results in an auditable review hold. Gemini 3.5 Flash-Lite telemetry estimates cost at $0.30 per million input tokens and $2.50 per million output tokens, including thinking tokens. Estimates for other model IDs are zero until a rate is configured in code. [Google Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing/#gemini-3.5-flash-lite)

## Features and evaluation

- Training covers January 2025 through April 2026, validation covers May through July 2026, and the held-out test covers August through October 2026. The novel anomaly appears only in September and October 2026.
- The batch and online paths share one SQLite query. Timestamps are UTC at second precision. Focal measurements, including parcel weight, are assumed available at scoring time. History uses only strictly earlier records. Customer order history excludes the focal order. Link counts include distinct other accounts on earlier orders. The 90-day return rate compares return and order events in the same window, so it can exceed one when returns refer to older orders. Evidence and labels stay outside the features.
- LightGBM uses class weighting and a sigmoid fitted on validation margins. The five largest absolute native TreeSHAP contributions explain the raw model margin. The IsolationForest uses scaled training inputs. The training anomaly distribution's 5th and 95th percentiles anchor scores at 0 and 0.65, with linear interpolation and clipping to `[0, 1]`.
- Triage escalates at `fraud_probability >= 0.35` or `anomaly_score >= 0.65`. Both signals or a fraud probability of at least 0.70 yield high risk. A single escalation signal otherwise yields medium risk. Remaining claims are low risk and auto-approved at the default thresholds.
- The CLI reports PR-AUC as average precision, Brier score for the calibrated probabilities, precision among the highest-probability 10% of claims, recall at the supervised threshold, the hybrid auto-approve rate, and novel recall under each gate. It also prints three held-out examples with end-to-end scoring latency and TreeSHAP contributions.
