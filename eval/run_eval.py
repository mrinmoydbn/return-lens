"""Run the reproducible Return Lens benchmark and write a Markdown report."""

import argparse
import math
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import sleep
from typing import Literal

import numpy as np
from dotenv import load_dotenv
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "src"))

from eval.benchmark_cases import (
    ALLOWED_ACTIONS, LOW_RISK, STRATA, VIP_DEFECT, BenchmarkClaim, GuardrailProbeResult,
    run_guardrail_probes, select_slice,
)
from return_lens.dataset import KNOWN_TYPOLOGIES, NOVEL_TYPOLOGY, generate_database, read_claim_context
from return_lens.investigator import (
    DEFAULT_GEMINI_MODEL, ClaimInvestigator, GeminiClaimInvestigator, MockClaimInvestigator,
    investigation_sources,
)
from return_lens.pipeline import ReturnTriagePipeline
from return_lens.schemas import ModelEvaluationReport, StrictModel, TriageCaseResponse
from return_lens.scorer import TEST_START, TriageScorer, load_labeled_frame, train_scorer
from return_lens.storage import CaseStore

PRICING = "https://ai.google.dev/gemini-api/docs/pricing/#gemini-3.5-flash-lite"


class LiveEvalError(RuntimeError):
    """A live run cannot proceed or publish its report."""


class LiveEvalCheckpoint(StrictModel):
    version: Literal[1] = 1
    model_name: str
    cases: dict[str, TriageCaseResponse]

    @classmethod
    def load(cls, path: Path, model_name: str) -> "LiveEvalCheckpoint":
        try:
            checkpoint = cls.model_validate_json(path.read_bytes())
        except FileNotFoundError:
            return cls(model_name=model_name, cases={})
        except ValidationError:
            raise LiveEvalError(f"Invalid live checkpoint at {path}. Use --clear-cache to start fresh.") from None
        if checkpoint.model_name != model_name:
            raise LiveEvalError(
                f"The checkpoint used {checkpoint.model_name}. Use --clear-cache to run with {model_name}."
            )
        return checkpoint

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".live-eval-", dir=path.parent) as directory:
            pending = Path(directory) / path.name
            pending.write_text(self.model_dump_json(indent=2), encoding="utf-8")
            pending.replace(path)


class UnitEconomics(StrictModel):
    hybrid_calls: float
    baseline_calls: int = 1000
    hybrid_latency_ms: float | None
    baseline_latency_ms: float | None
    hybrid_cost_usd: float | None
    baseline_cost_usd: float | None
    call_reduction: float
    latency_reduction: float | None
    cost_reduction: float | None


def calculate_unit_economics(
    ml_ms: float, escalation_rate: float, llm_ms: float | None, llm_cost: float | None,
) -> UnitEconomics:
    hybrid_ms = ml_ms + escalation_rate * llm_ms if llm_ms is not None else None
    baseline_cost = 1000 * llm_cost if llm_cost is not None else None
    return UnitEconomics(
        hybrid_calls=1000 * escalation_rate,
        hybrid_latency_ms=hybrid_ms,
        baseline_latency_ms=llm_ms,
        hybrid_cost_usd=escalation_rate * baseline_cost if baseline_cost is not None else None,
        baseline_cost_usd=baseline_cost,
        call_reduction=1 - escalation_rate,
        latency_reduction=1 - hybrid_ms / llm_ms if llm_ms else None,
        cost_reduction=1 - escalation_rate if baseline_cost else None,
    )


def _format(value: float | None, spec: str, prefix: str = "") -> str:
    return "N/A" if value is None else f"{prefix}{value:{spec}}"


def _rate(count: int, total: int) -> str:
    return f"{count / total:.2%} ({count}/{total})" if total else "N/A (0 eligible)"


def _action_ok(sample: BenchmarkClaim, result: TriageCaseResponse) -> bool:
    return result.final_recommended_action in ALLOWED_ACTIONS[sample.stratum]


def _typology_ok(sample: BenchmarkClaim, result: TriageCaseResponse) -> bool:
    return result.brief is not None and result.brief.suspected_typology == sample.expected_typology


def _md_cell(value: str) -> str:
    return value.replace("|", r"\|").replace("\r", " ").replace("\n", " ")


def _render_stage2(
    db_path: Path, observations: list[tuple[BenchmarkClaim, TriageCaseResponse]],
    probes: list[GuardrailProbeResult], live: bool,
) -> list[str]:
    low_risk = [result for sample, result in observations if sample.stratum == LOW_RISK]
    vip = [result for sample, result in observations if sample.stratum == VIP_DEFECT]
    reviewed = [(sample, result) for sample, result in observations if sample.stratum != LOW_RISK]
    parsed = sum(result.brief is not None for _, result in reviewed)
    before_count = before_valid = after_count = after_valid = 0
    for sample, result in reviewed:
        if result.brief is None or result.guardrail is None:
            continue
        _, _, policies = read_claim_context(db_path, sample.claim_id, include_policies=True)
        allowed = investigation_sources(result.ml_score, result.evidence, policies)
        retained = [citation.source_id for citation in result.brief.evidence_citations]
        emitted = retained + result.guardrail.invalid_citations_removed
        before_count += len(emitted)
        before_valid += sum(source_id in allowed for source_id in emitted)
        after_count += len(retained)
        after_valid += sum(source_id in allowed for source_id in retained)
    zero_cost = sum(not result.telemetry.llm_called and result.telemetry.estimated_cost_usd == 0 for result in low_risk)
    bypass_cost = sum(result.telemetry.estimated_cost_usd for result in low_risk)
    accuracy = sum(_typology_ok(sample, result) for sample, result in reviewed)
    appropriate = sum(_action_ok(sample, result) for sample, result in observations)
    no_vip_denials = sum(result.final_recommended_action != "deny_claim" for result in vip)
    caught = sum(probe.caught for probe in probes)
    lines = [
        "| Structured JSON validity | " + _rate(parsed, len(reviewed)) + " |",
        f"| Zero-cost low-risk bypass | {_rate(zero_cost, len(low_risk))}, ${bypass_cost:.4f} total |",
        "| Citation ID grounding before guardrail | " + _rate(before_valid, before_count) + " |",
        "| Citation ID grounding after guardrail | " + _rate(after_valid, after_count) + " |",
        "| Typology exact match on Stage 2 routes | " + _rate(accuracy, len(reviewed)) + " |",
        "| Final action appropriateness | " + _rate(appropriate, len(observations)) + " |",
        "| VIP non-denial | " + _rate(no_vip_denials, len(vip)) + " |",
        "| Deterministic guardrail probe catch rate | " + _rate(caught, len(probes)) + " |",
    ]
    if live:
        calls = [result.telemetry for _, result in reviewed if result.telemetry.llm_called]
        latencies = [telemetry.llm_ms for telemetry in calls]
        timing = f"{mean(latencies):.2f} / {np.percentile(latencies, 95):.2f} ms" if latencies else "N/A"
        cost = sum(telemetry.estimated_cost_usd for telemetry in calls)
        lines.extend([
            f"| Stage 2 latency, mean / p95 | {timing} |",
            f"| Slice cost from reported token usage | ${cost:.6f} |",
        ])
    lines.extend([
        "",
        "Structured validity uses the production investigator's strict brief parse in live mode. The mock "
        "constructs a typed brief locally. Grounding counts emitted citation IDs, including duplicates. "
        "The pre-guardrail count combines retained citations and the audit's stripped IDs.",
    ])
    return lines


def _render_diagnostics(
    observations: list[tuple[BenchmarkClaim, TriageCaseResponse]], probes: list[GuardrailProbeResult],
) -> list[str]:
    lines = [
        "## Accuracy breakdown by claim typology",
        "",
        "| Stratum | Cases | Stage 2 calls | Typology exact match | Appropriate final action |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for stratum in STRATA:
        rows = [(sample, result) for sample, result in observations if sample.stratum == stratum]
        count = len(rows)
        calls = sum(result.telemetry.llm_called for _, result in rows)
        exact = _rate(sum(_typology_ok(sample, result) for sample, result in rows), count)
        actions = _rate(sum(_action_ok(sample, result) for sample, result in rows), count)
        lines.append(f"| `{stratum}` | {count} | {calls} | {'Bypassed' if stratum == LOW_RISK else exact} | {actions} |")
    lines.extend([
        "",
        "Action rubric allows approval, evidence requests, or review for VIP defects. Confirmed physical "
        "or delivery contradictions warrant evidence requests, review, or evidence-backed denial. "
        "Serial-returner and novel-anomaly cases warrant evidence requests or review. "
        "Low-risk legitimate claims should auto-approve.",
        "",
        "## Failure and guardrail analysis",
        "",
        "| Claim ID | Stratum | Findings |",
        "| --- | --- | --- |",
    ])
    failures = []
    for sample, result in observations:
        issues = []
        if sample.stratum != LOW_RISK and not _typology_ok(sample, result):
            predicted = result.brief.suspected_typology if result.brief else "no valid brief"
            issues.append(f"Expected `{sample.expected_typology}`, got `{predicted}`.")
        if not _action_ok(sample, result):
            issues.append(f"Inappropriate final action `{result.final_recommended_action}`.")
        if result.telemetry.error_message:
            issues.append(result.telemetry.error_message)
        if result.guardrail:
            audit = result.guardrail
            if audit.invalid_citations_removed:
                ids = ", ".join(f"`{source}`" for source in audit.invalid_citations_removed)
                issues.append(f"Stripped IDs {ids}.")
            if audit.original_action != audit.final_action:
                issues.append(f"Changed action from `{audit.original_action}` to `{audit.final_action}`.")
            issues.extend(audit.policy_overrides)
        if issues:
            findings = _md_cell(" ".join(issues))
            failures.append(f"| `{sample.claim_id}` | `{sample.stratum}` | {findings} |")
    lines.extend(failures or ["| — | — | No failures or interventions recorded in the claim slice. |"])
    lines.extend([
        "", "### Deterministic guardrail probes", "",
        "| Fixture ID | Check | Outcome |", "| --- | --- | --- |",
    ])
    for probe in probes:
        lines.append(f"| `{probe.claim_id}` | {probe.probe} | {'Caught' if probe.caught else 'Missed'} |")
    return lines


def _collect_observations(
    pipeline: ReturnTriagePipeline, samples: list[BenchmarkClaim], *,
    live: bool, delay: float, cache_path: Path | None = None, resume: bool = False,
) -> list[tuple[BenchmarkClaim, TriageCaseResponse]]:
    model_name = pipeline.investigator.model_name
    checkpoint = (
        LiveEvalCheckpoint.load(cache_path, model_name) if resume and cache_path is not None
        else LiveEvalCheckpoint(model_name=model_name, cases={})
    )
    observations = []
    live_calls_seen = False
    review_total = sum(sample.stratum != LOW_RISK for sample in samples)
    review_index = 0
    for sample in samples:
        if not live or sample.stratum == LOW_RISK:
            result = pipeline.triage_claim(sample.claim_id, force_llm=sample.stratum == VIP_DEFECT)
            if live:
                print(f"{sample.claim_id} ({sample.stratum}) -> bypassed Gemini", flush=True)
        else:
            review_index += 1
            prefix = f"[{review_index:02d}/{review_total:02d}] {sample.claim_id} ({sample.stratum})"
            result = checkpoint.cases.get(sample.claim_id)
            cached = (
                result is not None and result.claim.claim_id == sample.claim_id and result.brief is not None
                and result.telemetry.llm_called and result.telemetry.error_message is None
            )
            if cached:
                pipeline.case_store.save_case(result)
            else:
                print(f"{prefix} -> running", flush=True)
                if live_calls_seen and delay:
                    sleep(delay)
                result = pipeline.triage_claim(sample.claim_id, force_llm=sample.stratum == VIP_DEFECT)
                live_calls_seen |= result.telemetry.llm_called
                if cache_path is not None:
                    checkpoint.cases[sample.claim_id] = result
                    checkpoint.save(cache_path)
            telemetry = result.telemetry
            if result.brief is None:
                status = f"FAILED ({telemetry.error_message or 'No valid brief'})"
            else:
                status = "ok (cached)" if cached else "ok"
            tokens = telemetry.prompt_tokens + telemetry.output_tokens
            print(f"{prefix} -> {status} | {telemetry.llm_ms:.0f}ms | {tokens} tok | attempts={telemetry.attempts}", flush=True)
        observations.append((sample, result))
    return observations


def run_benchmark(
    db_path: Path, scorer: TriageScorer, evaluation: ModelEvaluationReport, case_store: CaseStore,
    *, output_path: Path, live: bool = False, delay: float = 5.0,
    investigator: ClaimInvestigator | None = None, cache_path: Path | None = None,
    resume: bool = False, force_write: bool = False,
) -> None:
    """Evaluate the serving pipeline with labeled synthetic claims and a temporary audit store."""
    if not math.isfinite(delay) or delay < 0:
        raise ValueError("Delay must be finite and nonnegative.")
    if live and investigator is None:
        raise ValueError("Live benchmarking requires a configured investigator.")
    active_investigator = investigator if investigator is not None else MockClaimInvestigator()
    frame = load_labeled_frame(db_path)
    held_out = frame.loc[frame["claim_timestamp"] >= TEST_START]
    scores = [scorer.score_claim(db_path, claim_id) for claim_id in held_out["claim_id"]]
    samples = select_slice(db_path, scores, held_out)

    pipeline = ReturnTriagePipeline(db_path, scorer, active_investigator, case_store)
    observations = _collect_observations(
        pipeline, samples, live=live, delay=delay, cache_path=cache_path, resume=resume,
    )
    if live:
        reviews = [result for sample, result in observations if sample.stratum != LOW_RISK]
        if not any(result.brief is not None for result in reviews):
            failures = Counter(result.telemetry.error_message or "No valid brief returned." for result in reviews)
            details = " ".join(f"{count} × {reason}" for reason, count in failures.most_common())
            summary = f"Live evaluation produced 0 valid briefs out of {len(reviews)} reviews. {details}"
            if not force_write:
                raise LiveEvalError(f"{summary} Report left untouched. Use --force-write to write it anyway.")
            print(summary, file=sys.stderr, flush=True)
    _, example = observations[0]
    probes = run_guardrail_probes(example.claim, example.ml_score, example.evidence)

    by_id = {score.claim_id: score for score in scores}
    known_ids = held_out.loc[held_out["typology"].isin(KNOWN_TYPOLOGIES), "claim_id"]
    known_caught = sum(by_id[claim_id].fraud_probability >= scorer.escalation_prob_threshold for claim_id in known_ids)
    novel_ids = held_out.loc[held_out["typology"] == NOVEL_TYPOLOGY, "claim_id"]
    novel_supervised = sum(by_id[claim_id].fraud_probability >= scorer.escalation_prob_threshold for claim_id in novel_ids)
    novel_hybrid = sum(by_id[claim_id].escalate_to_llm for claim_id in novel_ids)
    escalated = sum(score.escalate_to_llm for score in scores)
    ml_mean = mean(score.scoring_ms for score in scores)
    ml_p95 = np.percentile([score.scoring_ms for score in scores], 95)
    default_routes = [result.telemetry for _, result in observations if result.ml_score.escalate_to_llm]
    calls = [telemetry for telemetry in default_routes if telemetry.llm_called]
    usage = [telemetry for telemetry in calls if telemetry.prompt_tokens > 0]
    llm_ms = mean(telemetry.llm_ms for telemetry in calls) if live and calls else None
    llm_cost = (
        mean(telemetry.estimated_cost_usd for telemetry in usage)
        if live and usage and len(usage) == len(default_routes) else None
    )
    economics = calculate_unit_economics(ml_mean, escalated / len(scores), llm_ms, llm_cost)
    mode = f"Live Gemini (`{active_investigator.model_name}`)" if live else "Offline mock"
    lines = [
        "# Return Lens benchmark",
        "",
        f"Run mode **{mode}**. Stage 1 uses {len(scores)} chronologically held-out synthetic claims. "
        f"Stage 2 uses a fixed {len(samples)}-claim stratified slice and {len(probes)} guardrail probes.",
        "",
        "## Executive summary",
        "",
        "### Stage 1 ML and triage gate",
        "",
        "| Metric | Result |",
        "| --- | ---: |",
        f"| PR-AUC (average precision) | {evaluation.pr_auc:.4f} |",
        f"| ROC-AUC | {evaluation.roc_auc:.4f} |",
        f"| Brier score | {evaluation.brier_score:.4f} |",
        f"| Precision@10% | {evaluation.precision_at_top_10pct:.2%} |",
        f"| Supervised recall on known typologies | {_rate(known_caught, len(known_ids))} |",
        f"| Novel anomaly recall, supervised only | {_rate(novel_supervised, len(novel_ids))} |",
        f"| Novel anomaly recall, hybrid LightGBM + IsolationForest | {_rate(novel_hybrid, len(novel_ids))} |",
        f"| Hybrid auto-approve rate | {_rate(len(scores) - escalated, len(scores))} |",
        f"| Hybrid escalation rate | {_rate(escalated, len(scores))} |",
        f"| ML scoring latency, mean / p95 | {ml_mean:.2f} / {ml_p95:.2f} ms |",
        "",
        "ML timings include point-in-time feature lookup, inference, and TreeSHAP for each claim. "
        "Known recall uses the supervised threshold and excludes the novel anomaly population.",
        "",
        "### Stage 2 investigator and guardrails",
        "",
        "| Metric | Result |",
        "| --- | ---: |",
        *_render_stage2(db_path, observations, probes, live),
        "",
        "The slice takes the lowest claim IDs in each stratum. Four VIP defect claims are forced through "
        "Stage 2 to exercise safety. The 20 intended reviews include the four VIP cases, 12 known-abuse "
        "cases, and four novel anomalies. Missing briefs count as failures for structured validity and typology.",
        "",
        "### Hybrid vs. LLM-only unit economics per 1,000 claims",
        "",
        "| Metric | Hybrid ML gate + Gemini | LLM-only projection | Reduction |",
        "| --- | ---: | ---: | ---: |",
        f"| LLM calls per 1,000 | {economics.hybrid_calls:.2f} | {economics.baseline_calls:,} | {economics.call_reduction:.4%} |",
        f"| Mean latency per claim (ms) | {_format(economics.hybrid_latency_ms, '.2f')} | "
        f"{_format(economics.baseline_latency_ms, '.2f')} | {_format(economics.latency_reduction, '.4%')} |",
        f"| Estimated Gemini cost per 1,000 (USD) | {_format(economics.hybrid_cost_usd, '.4f', '$')} | "
        f"{_format(economics.baseline_cost_usd, '.4f', '$')} | {_format(economics.cost_reduction, '.4%')} |",
        "",
        "The projection uses the unrounded held-out escalation rate. Hybrid latency is ML mean plus the "
        "escalation rate times mean Stage 2 latency. Both paths use the same per-call Stage 2 estimate "
        f"from {len(default_routes)} naturally escalated slice claims. The LLM-only path is a modeled "
        "baseline with a call on every claim. Forced VIP reviews, benchmark pacing, serving overhead, "
        "and infrastructure costs are outside the projection. Call counts refer to logical investigations.",
        "",
    ]
    if live:
        lines.extend([
            f"Economics sample telemetry covers {len(calls)}/{len(default_routes)} calls and "
            f"{len(usage)}/{len(default_routes)} calls with token usage. "
            f"Recorded usage totals {sum(item.prompt_tokens for item in usage):,} input and "
            f"{sum(item.output_tokens for item in usage):,} output tokens (including thinking tokens). "
            "Cost projections require complete usage for this sample and use standard paid-tier rates. "
            f"[Google Gemini API pricing]({PRICING})",
            "",
        ])
    else:
        lines.extend([
            "The offline mock incurs $0.0000 in provider charges. Gemini latency and token costs "
            "require live telemetry. The call-volume reduction is measurable offline.",
            "",
        ])
    lines.extend(_render_diagnostics(observations, probes))
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _preflight_hint(error: str) -> str:
    if "HTTP 401" in error or "HTTP 403" in error:
        return "Check GEMINI_API_KEY and confirm the key has access to the configured Gemini model."
    if "DNS" in error or "network" in error:
        return "Check your connection and DNS for generativelanguage.googleapis.com."
    if "TLS" in error:
        return "Check your system clock, trusted certificates, and any HTTPS-inspecting proxy."
    if "HTTP 429" in error:
        return "Check the project's Gemini quota and wait before retrying."
    if "HTTP 503" in error:
        return "Retry when the Gemini service is available."
    return "Check the configured model and Gemini API access."


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help=f"Use {DEFAULT_GEMINI_MODEL} and GEMINI_API_KEY.")
    parser.add_argument("--delay", type=float, default=5.0, help="Minimum seconds between live requests.")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "results.md", help="Report path.")
    parser.add_argument("--no-preflight", action="store_true", help="Skip the live model-access check.")
    parser.add_argument("--resume", action="store_true", help="Reuse successful live reviews from the checkpoint.")
    parser.add_argument("--clear-cache", action="store_true", help="Discard the checkpoint and start a fresh live run.")
    parser.add_argument("--force-write", action="store_true", help="Write the report even if every live review fails.")
    args = parser.parse_args(argv)
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be finite and nonnegative.")
    if not args.live and (args.no_preflight or args.resume or args.clear_cache or args.force_write):
        parser.error("--no-preflight, --resume, --clear-cache, and --force-write require --live.")

    investigator = None
    cache_path = None
    if args.live:
        load_dotenv(ROOT / ".env")
        key = os.getenv("GEMINI_API_KEY", "").strip()
        if not key:
            parser.error("--live requires GEMINI_API_KEY in .env or the environment.")
        investigator = GeminiClaimInvestigator(
            model_name=DEFAULT_GEMINI_MODEL, api_key=key, retry_delay_floor=args.delay,
        )
    try:
        if investigator is not None:
            if not args.no_preflight:
                print("Checking Gemini model access...", flush=True)
                if error := investigator.preflight():
                    raise LiveEvalError(
                        f"Gemini preflight failed. {error} {_preflight_hint(error)} "
                        "Use --no-preflight to skip this check."
                    )
                print("Gemini preflight passed. Preparing benchmark claims...", flush=True)
            else:
                print("Preparing live benchmark claims...", flush=True)
            cache_path = ROOT / "storage" / "live_eval_cache.json"
            if args.clear_cache:
                cache_path.unlink(missing_ok=True)
        with TemporaryDirectory(prefix="return-lens-eval-") as directory:
            work = Path(directory)
            db_path = generate_database(work / "returns.db")
            scorer, evaluation = train_scorer(db_path)
            run_benchmark(
                db_path, scorer, evaluation, CaseStore(work / "cases.db"),
                output_path=args.output, live=args.live, delay=args.delay, investigator=investigator,
                cache_path=cache_path, resume=args.resume and not args.clear_cache, force_write=args.force_write,
            )
    except (LiveEvalError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    finally:
        if investigator is not None:
            investigator.close()
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
