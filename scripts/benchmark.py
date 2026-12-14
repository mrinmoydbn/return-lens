"""Print an offline performance and token-cost profile as JSON."""

import argparse
import json
import platform
import sys
import tracemalloc
from collections.abc import Callable
from functools import partial
from importlib.metadata import version
from itertools import cycle, islice
from math import ceil
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from return_lens.dataset import generate_database, read_claim_context
from return_lens.investigator import (
    DEFAULT_GEMINI_MODEL, _PRICES, GeminiClaimInvestigator, MockClaimInvestigator,
)
from return_lens.pipeline import ReturnTriagePipeline
from return_lens.scorer import train_scorer
from return_lens.storage import CaseStore

SEED = 42
PRESETS = {
    "triage_auto_approve": "R03455",
    "triage_known_ring": "R03457",
    "triage_novel_anomaly": "R03705",
}
BYTES_PER_TOKEN = 4


def measure(operation: Callable[[str], object], claim_ids: list[str]) -> dict:
    for claim_id in dict.fromkeys(claim_ids):
        operation(claim_id)

    elapsed = []
    run_started = perf_counter()
    for claim_id in claim_ids:
        started = perf_counter()
        operation(claim_id)
        elapsed.append(perf_counter() - started)
    run_seconds = perf_counter() - run_started

    # Trace a separate run so allocation instrumentation does not distort timing.
    tracemalloc.start()
    try:
        for claim_id in claim_ids:
            operation(claim_id)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return {
        "samples": len(elapsed),
        "p50_ms": median(elapsed) * 1000,
        "p95_ms": sorted(elapsed)[ceil(0.95 * len(elapsed)) - 1] * 1000,
        "requests_per_second": len(elapsed) / run_seconds,
        "peak_python_mib": peak / 2**20,
    }


class TokenEstimateClient:
    """Duck-type the SDK's models endpoint without opening a network client."""

    def __init__(self, response_text: str) -> None:
        self.models = self
        self.response_text = response_text

    def generate_content(self, *, model, contents, config) -> SimpleNamespace:
        input_parts = (contents, config.system_instruction, json.dumps(config.response_json_schema))
        input_bytes = sum(len(part.encode("utf-8")) for part in input_parts)
        usage = SimpleNamespace(
            prompt_token_count=ceil(input_bytes / BYTES_PER_TOKEN),
            candidates_token_count=ceil(len(self.response_text.encode("utf-8")) / BYTES_PER_TOKEN),
            thoughts_token_count=0,
        )
        return SimpleNamespace(text=self.response_text, usage_metadata=usage)


def project_cost(pipeline: ReturnTriagePipeline) -> dict:
    estimates = []
    for operation, claim_id in PRESETS.items():
        score = pipeline.scorer.score_claim(pipeline.db_path, claim_id)
        if score.escalate_to_llm != (operation != "triage_auto_approve") or (
            operation == "triage_novel_anomaly" and score.escalation_reasons != ["anomaly_score_threshold"]
        ):
            raise RuntimeError(f"Preset {claim_id} no longer follows the expected route for {operation}.")
        claim, evidence, policies = read_claim_context(pipeline.db_path, claim_id, include_policies=True)
        mock_brief, _ = pipeline.investigator.investigate(claim, score, evidence, policies)
        client = TokenEstimateClient(mock_brief.model_dump_json())
        investigator = GeminiClaimInvestigator(model_name=DEFAULT_GEMINI_MODEL, api_key="", client=client)
        _, estimate = investigator.investigate(claim, score, evidence, policies)
        if estimate.error_message:
            raise RuntimeError(estimate.error_message)
        estimates.append((score.escalate_to_llm, estimate))

    routed = [estimate for escalate, estimate in estimates if escalate]
    input_rate, output_rate = _PRICES[DEFAULT_GEMINI_MODEL]
    ungated_cost = 1000 * mean(estimate.estimated_cost_usd for _, estimate in estimates)
    gated_cost = 1000 * sum(estimate.estimated_cost_usd for estimate in routed) / len(estimates)
    return {
        "model": DEFAULT_GEMINI_MODEL,
        "pricing_url": "https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite",
        "input_usd_per_million_tokens": input_rate,
        "output_usd_per_million_tokens": output_rate,
        "assumed_utf8_bytes_per_token": BYTES_PER_TOKEN,
        "scope": "Prompt, system instructions, schema and mock reply. Excludes thinking, protocol overhead and retries.",
        "mean_estimated_input_tokens_per_routed_claim": mean(item.prompt_tokens for item in routed),
        "mean_estimated_output_tokens_per_routed_claim": mean(item.output_tokens for item in routed),
        "gated_preset_count": len(estimates) - len(routed),
        "ungated_estimated_usd_per_1000_claims": ungated_cost,
        "gated_estimated_usd_per_1000_claims": gated_cost,
        "gating_estimated_savings_usd_per_1000_claims": ungated_cost - gated_cost,
        "offline_provider_requests": 0,
        "offline_provider_cost_usd": 0.0,
    }


def run_benchmark(repetitions: int) -> dict:
    with TemporaryDirectory(prefix="return-lens-benchmark-") as directory:
        root = Path(directory)
        db_path = generate_database(root / "returns.db", seed=SEED)
        scorer, _ = train_scorer(db_path, seed=SEED)
        pipeline = ReturnTriagePipeline(db_path, scorer, MockClaimInvestigator(), CaseStore(root / "cases.db"))
        metrics = {
            "stage_1_score": measure(
                partial(scorer.score_claim, db_path), list(islice(cycle(PRESETS.values()), repetitions)),
            ),
        }
        for operation, claim_id in PRESETS.items():
            metrics[operation] = measure(pipeline.triage_claim, [claim_id] * repetitions)

        return {
            "platform": platform.platform(),
            "architecture": platform.machine(),
            "python": platform.python_version(),
            "dependencies": {
                name: version(name) for name in ("numpy", "pandas", "scikit-learn", "lightgbm", "pydantic")
            },
            "seed": SEED,
            "presets": PRESETS,
            "metrics": metrics,
            "cost_projection": project_cost(pipeline),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="Use three samples per operation for a quick check.")
    args = parser.parse_args()
    print(json.dumps(run_benchmark(repetitions=3 if args.smoke else 30), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
