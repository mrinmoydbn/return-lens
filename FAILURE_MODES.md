# Return Lens failure modes

All claim IDs, evidence, and notes below come from the seed-42 synthetic warehouse or were written for offline probes. The observations use the default Stage 1 thresholds and local FastAPI test clients or direct guardrail calls.

## 1. A known abuse pattern can pass the ML gate

- **Scenario / input pattern.** Triage held-out synthetic claim `R03485`, labeled `serial_returner` in the evaluation warehouse.
- **Observed behavior.** The pipeline returned `approve_refund` with no investigation brief.
- **Root cause.** `TriageScorer.score_claim` escalates only when either threshold fires. `ReturnTriagePipeline.triage_claim` defaults to approval and bypasses the investigator when both scores stay below their thresholds. [Scoring](src/return_lens/scorer.py#L73) · [Pipeline](src/return_lens/pipeline.py#L25)
- **Current guardrail / mitigation.** Either score can independently trigger review, and an analyst can force review for a selected claim.
- **Production upgrade path.** Sample auto-approvals for review by risk and cohort, join delayed outcomes to audit records, and monitor miss rates before changing thresholds.

## 2. A valid citation ID can carry an unsupported quote

- **Scenario / input pattern.** Set QC `QC:Q03457` to “Routine intake completed.” Submit a brief that cites that ID with the snippet “The carton was empty.”
- **Observed behavior.** The guardrail reported `passed=True` and retained the unsupported snippet.
- **Root cause.** `validate_brief_with_guardrail` checks membership in the source map and preserves the supplied snippet for every recognized ID. [Guardrail](src/return_lens/guardrail.py#L38)
- **Current guardrail / mitigation.** Unknown IDs are stripped. The console provides the original evidence for analysts to compare against the brief.
- **Production upgrade path.** Generate quoted text from verified spans in versioned source records. Flag summaries that lack a supporting span for analyst review.

## 3. A restocking fee can pass without an applicable policy

- **Scenario / input pattern.** Submit a `partial_restocking_fee` brief that cites a routine QC note. Pass an empty policy list to the guardrail.
- **Observed behavior.** The fee recommendation survived and the guardrail reported `passed=True`.
- **Root cause.** `validate_brief_with_guardrail` holds adverse recommendations when all citations fail. The remaining action checks apply only to denials. The fee-specific requirement resides in Gemini's prompt. [Guardrail](src/return_lens/guardrail.py#L38) · [Investigator instructions](src/return_lens/investigator.py#L45)
- **Current guardrail / mitigation.** The prompt asks for an applicable retrieved policy, and an analyst can record a different decision.
- **Production upgrade path.** Resolve policy applicability by effective date, category, and return reason. Require an eligible policy decision and its version before proposing a fee.

## 4. Equivalent QC wording can produce different denial decisions

- **Scenario / input pattern.** Use a non-VIP claim with matching item weights and a grounded denial brief. Compare “Serial number mismatch confirmed.” with “Inspection confirmed that the serial numbers do not match.”
- **Observed behavior.** The first note preserved `deny_claim`. The second changed it to `hold_for_fraud_review` with a missing-contradiction override.
- **Root cause.** `_statements` normalizes case, whitespace, and sentence punctuation. `validate_brief_with_guardrail` intersects those complete statements with a fixed set of recognized contradictions. [Guardrail](src/return_lens/guardrail.py#L34)
- **Current guardrail / mitigation.** Unrecognized wording falls back to review when other contradiction checks also fail.
- **Production upgrade path.** Capture structured QC findings with provenance and explicit confirmation status. Test the ingestion mapping against positive, negative, and uncertain notes.

## 5. A missing evidence row breaks low-risk triage

- **Scenario / input pattern.** In a temporary warehouse, delete the evidence row for `R03455` and submit `POST /triage/R03455`.
- **Observed behavior.** The API returned HTTP 500. `GET /cases/R03455` returned HTTP 404 because the run had no audit record.
- **Root cause.** `read_claim_context` requires an evidence row even on the bypass path. It raises `ValueError` before `ReturnTriagePipeline.triage_claim` can save the case, and the triage endpoint only translates `KeyError`. [Warehouse read](src/return_lens/dataset.py#L342) · [Pipeline](src/return_lens/pipeline.py#L25) · [API endpoint](src/return_lens/api.py#L181)
- **Current guardrail / mitigation.** The error stops the approval path. The console displays the backend error.
- **Production upgrade path.** Validate evidence completeness during ingestion. Persist an explicit review hold and a diagnostic for incomplete claims.

## 6. Gemini configuration failures leave reviews incomplete

- **Scenario / input pattern.** Use `GeminiClaimInvestigator(api_key="")` and submit the anomaly preset `R03705` for triage.
- **Observed behavior.** The API returned HTTP 200 with an audited `hold_for_fraud_review`, a missing-key diagnostic, zero attempts, and an empty brief.
- **Root cause.** `GeminiClaimInvestigator.investigate` exits early without a client. `ReturnTriagePipeline.triage_claim` retains its default review action and persists the telemetry. [Investigator](src/return_lens/investigator.py#L202) · [Pipeline](src/return_lens/pipeline.py#L25)
- **Current guardrail / mitigation.** The escalated claim stays on hold with a diagnostic. The live evaluation CLI offers a provider-access preflight.
- **Production upgrade path.** Surface investigator availability separately from warehouse readiness. Alert on review backlog and requeue affected runs after service recovery.

## 7. Retrying triage repeats the investigation

- **Scenario / input pattern.** Send two identical `POST /triage/R03457` requests against the mock backend, as with a retry after a response timeout.
- **Observed behavior.** Both requests created briefs and distinct case IDs. `GET /cases/R03457` returned the second run.
- **Root cause.** `ReturnTriagePipeline.triage_claim` generates a new UUID on each execution. `CaseStore.save_case` inserts each run, and `_latest_for_claim` reads the newest sequence. [Pipeline](src/return_lens/pipeline.py#L25) · [Case store](src/return_lens/storage.py#L27)
- **Current guardrail / mitigation.** Each run keeps an audit record, and the console can reopen a specific run. The timeout message tells analysts to refresh recent audits before retrying.
- **Production upgrade path.** Persist an idempotency key per triage request before investigator work. Return the original run for repeated keys and let deliberate reruns use a new key.

## 8. Queue pagination repeats the full scoring workload

- **Scenario / input pattern.** Request `/queue?limit=1&offset=0`, then `/queue?limit=1&offset=1`, wrapping the feature and scorer calls to observe their inputs.
- **Observed behavior.** Each response returned a single item. Each request rebuilt the warehouse feature frame and scored the entire held-out batch.
- **Root cause.** The `queue` route inside `create_app` builds features, scores the held-out rows, filters them and computes totals before slicing the page. [Queue route](src/return_lens/api.py#L144)
- **Current guardrail / mitigation.** The API caps response size and calculates totals before slicing, so summaries are consistent across pages of the same queue state.
- **Production upgrade path.** Materialize point-in-time features and versioned queue scores. Serve pages and summaries from indexed snapshots, with incremental refresh for new claims and distinct audit state.
