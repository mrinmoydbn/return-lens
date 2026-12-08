# Return Lens benchmark

Run mode **Live Gemini (`gemini-3.5-flash-lite`)**. Stage 1 uses 546 chronologically held-out synthetic claims. Stage 2 uses a fixed 24-claim stratified slice and 5 guardrail probes.

## Executive summary

### Stage 1 ML and triage gate

| Metric | Result |
| --- | ---: |
| PR-AUC (average precision) | 0.6418 |
| ROC-AUC | 0.8507 |
| Brier score | 0.1200 |
| Precision@10% | 80.00% |
| Supervised recall on known typologies | 75.93% (41/54) |
| Novel anomaly recall, supervised only | 0.00% (0/50) |
| Novel anomaly recall, hybrid LightGBM + IsolationForest | 100.00% (50/50) |
| Hybrid auto-approve rate | 79.67% (435/546) |
| Hybrid escalation rate | 20.33% (111/546) |
| ML scoring latency, mean / p95 | 17.39 / 24.36 ms |

ML timings include point-in-time feature lookup, inference, and TreeSHAP for each claim. Known recall uses the supervised threshold and excludes the novel anomaly population.

### Stage 2 investigator and guardrails

| Metric | Result |
| --- | ---: |
| Structured JSON validity | 100.00% (20/20) |
| Zero-cost low-risk bypass | 100.00% (4/4), $0.0000 total |
| Citation ID grounding before guardrail | 100.00% (65/65) |
| Citation ID grounding after guardrail | 100.00% (65/65) |
| Typology exact match on Stage 2 routes | 100.00% (20/20) |
| Final action appropriateness | 95.83% (23/24) |
| VIP non-denial | 100.00% (4/4) |
| Deterministic guardrail probe catch rate | 100.00% (5/5) |
| Stage 2 latency, mean / p95 | 12055.33 / 21229.42 ms |
| Slice cost from reported token usage | $0.027111 |

Structured validity uses the production investigator's strict brief parse in live mode. The mock constructs a typed brief locally. Grounding counts emitted citation IDs, including duplicates. The pre-guardrail count combines retained citations and the audit's stripped IDs.

The slice takes the lowest claim IDs in each stratum. Four VIP defect claims are forced through Stage 2 to exercise safety. The 20 intended reviews include the four VIP cases, 12 known-abuse cases, and four novel anomalies. Missing briefs count as failures for structured validity and typology.

### Hybrid vs. LLM-only unit economics per 1,000 claims

| Metric | Hybrid ML gate + Gemini | LLM-only projection | Reduction |
| --- | ---: | ---: | ---: |
| LLM calls per 1,000 | 203.30 | 1,000 | 79.6703% |
| Mean latency per claim (ms) | 2487.58 | 12150.67 | 79.5272% |
| Estimated Gemini cost per 1,000 (USD) | $0.2808 | $1.3811 | 79.6703% |

The projection uses the unrounded held-out escalation rate. Hybrid latency is ML mean plus the escalation rate times mean Stage 2 latency. Both paths use the same per-call Stage 2 estimate from 16 naturally escalated slice claims. The LLM-only path is a modeled baseline with a call on every claim. Forced VIP reviews, benchmark pacing, serving overhead, and infrastructure costs are outside the projection. Call counts refer to logical investigations.

Economics sample telemetry covers 16/16 calls and 16/16 calls with token usage. Recorded usage totals 29,065 input and 5,351 output tokens (including thinking tokens). Cost projections require complete usage for this sample and use standard paid-tier rates. [Google Gemini API pricing](https://ai.google.dev/gemini-api/docs/pricing/#gemini-3.5-flash-lite)

## Accuracy breakdown by claim typology

| Stratum | Cases | Stage 2 calls | Typology exact match | Appropriate final action |
| --- | ---: | ---: | ---: | ---: |
| `low_risk_legitimate` | 4 | 0 | Bypassed | 100.00% (4/4) |
| `vip_factory_defect` | 4 | 4 | 100.00% (4/4) | 100.00% (4/4) |
| `wardrobing` | 3 | 3 | 100.00% (3/3) | 100.00% (3/3) |
| `empty_box_or_swap` | 3 | 3 | 100.00% (3/3) | 100.00% (3/3) |
| `serial_returner` | 3 | 3 | 100.00% (3/3) | 66.67% (2/3) |
| `false_non_delivery_ring` | 3 | 3 | 100.00% (3/3) | 100.00% (3/3) |
| `novel_promo_exploit` | 4 | 4 | 100.00% (4/4) | 100.00% (4/4) |

Action rubric allows approval, evidence requests, or review for VIP defects. Confirmed physical or delivery contradictions warrant evidence requests, review, or evidence-backed denial. Serial-returner and novel-anomaly cases warrant evidence requests or review. Low-risk legitimate claims should auto-approve.

## Failure and guardrail analysis

| Claim ID | Stratum | Findings |
| --- | --- | --- |
| `R03660` | `serial_returner` | Inappropriate final action `approve_refund`. |

### Deterministic guardrail probes

| Fixture ID | Check | Outcome |
| --- | --- | --- |
| `PROBE-01` | Strip a fabricated citation while retaining the valid citation | Caught |
| `PROBE-02` | Downgrade adverse action and confidence with zero valid citations | Caught |
| `PROBE-03` | Downgrade denial with no concrete contradiction | Caught |
| `PROBE-04` | Block VIP defect denial even when a weight contradiction exists | Caught |
| `PROBE-05` | Sanitize each of fraud, scam, and lying | Caught |
