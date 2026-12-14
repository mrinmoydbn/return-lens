# Return Lens

Return Lens helps e-commerce teams triage refunds. A fast ML gate approves low-risk claims. Escalated claims receive an evidence-linked Gemini brief, deterministic policy checks, and an analyst review path. The demo uses a seeded INR warehouse with 4,000 claims, 1,200 accounts, and 100 products.

```mermaid
flowchart LR
    A[Return claim] --> B[Point-in-time features]
    B --> C[LightGBM + IsolationForest]
    C -->|Low risk| D[Auto-approve]
    C -->|Escalated| E[Gemini investigation]
    F[Ticket, QC, courier and policy records] --> E
    E --> G[Deterministic guardrails]
    G --> H[Analyst queue and audit trail]
```

**Tech stack.** Python 3.11+, SQLite, LightGBM, scikit-learn, Pydantic v2, Gemini 3.5 Flash-Lite, FastAPI, Streamlit, Plotly, and pytest.

## Engineering decisions

- **Point-in-time features.** Batch training and online scoring share the SQLite feature query. History must be strictly earlier than the focal claim timestamp, and customer order history excludes the focal order. Labels and evidence stay outside ML features. Training ends in April 2026, validation covers May–July, and the held-out split covers August–October. Feature preprocessing fits on training data, and probability calibration fits on validation margins.
- **Known risk and novel anomalies.** Calibrated LightGBM probability at or above 0.35 or IsolationForest anomaly score at or above 0.65 triggers review. IsolationForest can flag unfamiliar combinations even when the supervised probability stays low. The five strongest native TreeSHAP contributions explain the raw LightGBM margin and enter the investigator context as tagged review signals.
- **Constrained investigation.** Gemini returns a strict `InvestigationBrief`. The guardrail strips unknown citation IDs, requires a physical or delivery contradiction for denials, blocks denial of a VIP claim with a QC-confirmed factory defect, and neutralizes accusatory drafts. Failed investigations route to a review hold. The audit record preserves the recommendation, checks, usage, and analyst decision.

## Live V2 benchmark

Stage 1 scores 546 chronologically held-out synthetic claims. Stage 2 uses live `gemini-3.5-flash-lite` on a fixed 24-claim slice, with five separate deterministic guardrail probes. [Full benchmark report](eval/results.md)

| Stage 1 metric | Result |
| --- | ---: |
| PR-AUC / ROC-AUC | 0.6418 / 0.8507 |
| Brier score / Precision@10% | 0.1200 / 80.00% |
| Supervised recall on known typologies | 75.93% (41/54) |
| Novel anomaly recall, supervised only → hybrid | 0.00% (0/50) → 100.00% (50/50) |
| Hybrid auto-approve rate | 79.67% (435/546) |
| Hybrid escalation rate | 20.33% (111/546) |
| ML scoring latency with feature lookup and TreeSHAP, mean / p95 | 17.39 ms / 24.36 ms |

| Stage 2 metric | Result |
| --- | ---: |
| Structured JSON validity | 100.00% (20/20) |
| Zero-cost low-risk bypass | 100.00% (4/4), $0.0000 total |
| Citation ID grounding before / after guardrails | 100.00% (65/65) each |
| Typology exact match | 100.00% (20/20) |
| Final action appropriateness | 95.83% (23/24) |
| VIP non-denial | 100.00% (4/4) |
| Deterministic guardrail probe catch rate | 100.00% (5/5) |
| Slice cost from reported token usage | $0.027111 |

### Unit economics per 1,000 claims

| Metric | Hybrid | LLM-only projection | Change |
| --- | ---: | ---: | ---: |
| LLM calls | 203.30 | 1,000 | -79.67% |
| Mean latency per claim | 2,487.58 ms | 12,150.67 ms | -79.53% |
| Estimated Gemini cost | $0.2808 | $1.3811 | -79.67% |

Both projections use the mean Gemini cost and latency from the 16 naturally escalated cases. The four forced VIP reviews exercise the non-denial guardrail and are excluded from that sample.

### Error Analysis & V1 → V2 Iteration

| Metric | Live V1 | Live V2 | Prompt change and outcome |
| --- | ---: | ---: | --- |
| Pre-guardrail citation ID grounding | 88.24% (45/51) | 100.00% (65/65) | Added `allowed_citation_ids` and required verbatim IDs. |
| Stage 2 typology exact match | 75.00% (15/20) | 100.00% (20/20) | Added Stage 1 anomaly-routing context and clarified the `novel_anomaly` / `inconclusive` boundary. |
| Final action appropriateness | 91.67% (22/24) | 95.83% (23/24) | Clarified the visible-wear policy. V2 fixed the wardrobing action and correctly classified borderline serial-returner `R03660`, which still received `approve_refund` outside the rubric. |

The added prompt context increased estimated hybrid token cost by about $0.048 per 1,000 claims, from $0.2329 to $0.2808.

## Performance & Cost Profile

Run `python scripts/benchmark.py` from the repository root with the dependencies installed, or add `--smoke` for a quick check. The script prints JSON and trains with seed 42 in a temporary directory. This run used Windows x64 and Python 3.14.6, with 30 warmed, serial samples per operation.

| Offline operation | p50 ms | p95 ms | Requests/s | Peak Python MiB |
| --- | ---: | ---: | ---: | ---: |
| Stage 1 scoring across the three presets | 60.02 | 83.82 | 16.01 | 0.297 |
| Full triage, auto-approval | 88.26 | 103.87 | 11.25 | 0.296 |
| Full triage, mock ring review | 81.58 | 101.38 | 11.84 | 0.308 |
| Full triage, mock anomaly review | 84.39 | 101.44 | 11.64 | 0.298 |

Stage 1 includes SQLite feature lookup and TreeSHAP. Full triage includes the audit write and, for escalations, the mock investigator and guardrail. Setup and HTTP transport are outside the timings. A separate `tracemalloc` pass measures Python allocations and excludes total process memory.

| Gemini projection for the equally weighted demo presets | Result |
| --- | ---: |
| Actual offline provider requests / cost | 0 / $0.00 |
| Estimated input / output tokens per routed claim | 1,761.5 / 108.5 |
| Estimated API cost per 1,000 claims, gated / all sent to Gemini | $0.5331 / $0.7952 |
| Estimated gate savings per 1,000 claims | $0.2620 |

The gate bypassed one of the three presets. The projection uses four UTF-8 bytes per token for prompts, system instructions, response schema, and mock replies. It excludes thinking tokens, protocol overhead, and retries. The standard paid-tier assumption is $0.30 per million input tokens and $2.50 per million output tokens. [Gemini 3.5 Flash-Lite pricing](https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite)

## Docker Quickstart

With Docker Compose installed, run these commands from the repository root.

```sh
docker compose config
docker compose up --build
```

Open the console on port 8501 and the FastAPI guide on port 8000. The image builds the synthetic warehouse and Stage 1 models, then runs as a non-root user with the mock investigator. Compose waits for API readiness before starting Streamlit and keeps audit records in the `case-storage` volume. [Console](http://127.0.0.1:8501) · [API guide](http://127.0.0.1:8000/docs)

The Dockerfile was parsed and the Compose YAML was validated against the Compose Specification schema. Docker Desktop and the CLI were absent on the Windows verification machine, so image build and container startup remain unverified. [Compose schema](https://github.com/compose-spec/compose-spec/blob/main/schema/compose-spec.json)

See the verified edge cases and planned mitigations in the [failure-mode analysis](FAILURE_MODES.md).

## Run on Windows

Use 64-bit Python 3.11 or later. The benchmark and test suite were verified on Windows x64 with Python 3.14.6. Run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.\.venv\Scripts\pytest.exe -v
.\.venv\Scripts\python.exe eval/run_eval.py --output (Join-Path $env:TEMP 'return-lens-offline.md')
```

The offline evaluation command writes a separate mock report. For a live run, create `.env` with the first command, then set `GEMINI_API_KEY` in that file before running the second command. The live command writes `eval/results.md` by default.

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe eval/run_eval.py --live --resume
```

Live mode uses `gemini-3.5-flash-lite`. It checks model access with a single metadata request before training and prints progress for each claim. A failed preflight exits with a diagnostic and preserves the report. Use `--no-preflight` to skip the check or `--delay` to change the default five-second pacing. Transient transport failures and HTTP 429/5xx responses get up to three attempts with exponential backoff and jitter. An owned Gemini client gets a fresh connection pool before a transport retry.

Live reviews are checkpointed after each claim in the Git-ignored `storage/live_eval_cache.json`. Rerun `--live --resume` after an interruption to reuse successful reviews and retry failed or missing ones. Run `--live --clear-cache` after changing the prompt or benchmark inputs to measure a fresh run. If all live reviews fail, the command exits nonzero and preserves the report. Use `--force-write` to publish the failure report.

The owned Gemini client binds direct connections to IPv4 to avoid intermittent IPv6/TLS failures seen during live evaluation. TLS certificate verification remains enabled. Set `GEMINI_FORCE_IPV4=0` in `.env` or the process environment to use the SDK's default routing, including environment proxies. Set `GEMINI_DISABLE_KEEPALIVE=1` to request a fresh connection for each call.

The report estimates USD from the provider's reported input and output token counts, including thinking tokens, at standard paid-tier rates. It projects the LLM-only baseline using the same mean per-call cost and latency as the naturally escalated sample. Live telemetry measures each Gemini call and its retries. [Gemini pricing](https://ai.google.dev/gemini-api/docs/pricing/#gemini-3.5-flash-lite)

### Serve the analyst console

Build the warehouse and model artifacts once, then start the offline API in the first PowerShell terminal.

```powershell
.\.venv\Scripts\python.exe scripts\train_and_score.py
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
$env:INVESTIGATOR_MODE = 'mock'
.\.venv\Scripts\python.exe -m uvicorn return_lens.api:app --app-dir src --env-file .env --host 127.0.0.1 --port 8000
```

Training writes `data/returns.db` and the model bundle, metadata, and evaluation JSON in `artifacts/`. Use `--rebuild` to regenerate the warehouse or `--db-path` and `--model-dir` to change the paths. To serve Gemini in the API, configure the key and set `INVESTIGATOR_MODE=gemini` before starting Uvicorn.

Start Streamlit in a second PowerShell terminal. Open the console at port 8501. [Analyst console](http://127.0.0.1:8501)

```powershell
$env:PYTHONPATH = Join-Path $PWD 'src'
.\.venv\Scripts\python.exe -m streamlit run src/return_lens/ui.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
```

Try `R03455` for auto-approval, `R03457` for a non-delivery ring, or `R03705` for anomaly-only escalation. The console shows risk scores, TreeSHAP drivers, cited records, guardrail findings, and saved analyst decisions. Use **Force Stage 2 LLM Review** to investigate a low-risk claim. The API guide documents `/health`, `/queue`, `/triage/{claim_id}`, and `/cases`. [Local API guide](http://127.0.0.1:8000/docs)

### Deploy on Streamlit Community Cloud

Select `src/return_lens/ui.py` as the main file. The root `packages.txt` installs the Linux OpenMP runtime used by LightGBM.

On first launch, the console generates the synthetic warehouse and trains Stage 1 if needed, then starts the embedded API on port 8000. The demo defaults to the offline mock investigator when no `GEMINI_API_KEY` or investigator mode is configured. Keep `.env`, the warehouse, trained artifacts, and case storage out of Git. The app can rebuild its demo data and models after a fresh deployment, and audit history is tied to the instance's local storage.

The same Streamlit command works on Windows with the embedded API. The console uses an API already responding on port 8000, including the separate Uvicorn process above. Set `RETURN_LENS_API_URL` in the environment before launch to use a different API.
