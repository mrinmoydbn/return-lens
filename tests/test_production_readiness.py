"""Smoke-test the offline production benchmark as a CLI."""

import json
import math
import subprocess
import sys
from pathlib import Path


def test_benchmark_smoke_emits_valid_metrics(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py"
    result = subprocess.run(
        [sys.executable, str(script), "--smoke"], cwd=tmp_path,
        capture_output=True, text=True, timeout=180, check=False,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert set(report["metrics"]) == {
        "stage_1_score", "triage_auto_approve", "triage_known_ring", "triage_novel_anomaly",
    }
    for metrics in report["metrics"].values():
        assert metrics["samples"] == 3
        for name in ("p50_ms", "p95_ms", "requests_per_second", "peak_python_mib"):
            assert type(metrics[name]) in (int, float)
            assert math.isfinite(metrics[name]) and metrics[name] > 0
        assert metrics["p50_ms"] <= metrics["p95_ms"]

    cost = report["cost_projection"]
    assert cost["offline_provider_requests"] == cost["offline_provider_cost_usd"] == 0
    for name in (
        "mean_estimated_input_tokens_per_routed_claim", "mean_estimated_output_tokens_per_routed_claim",
        "ungated_estimated_usd_per_1000_claims", "gated_estimated_usd_per_1000_claims",
        "gating_estimated_savings_usd_per_1000_claims",
    ):
        assert type(cost[name]) in (int, float)
        assert math.isfinite(cost[name]) and cost[name] > 0
    assert cost["gated_estimated_usd_per_1000_claims"] < cost["ungated_estimated_usd_per_1000_claims"]
