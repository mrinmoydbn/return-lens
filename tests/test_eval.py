from collections import Counter

import pytest
from google import genai

from eval import run_eval
from eval.benchmark_cases import LOW_RISK, STRATA, VIP_DEFECT, run_guardrail_probes, select_slice
from return_lens.dataset import read_claim_context
from return_lens.investigator import DEFAULT_GEMINI_MODEL, MockClaimInvestigator
from return_lens.schemas import EvidenceCitation, LLMTelemetry
from return_lens.scorer import TEST_START, load_labeled_frame
from return_lens.storage import CaseStore


@pytest.fixture(autouse=True)
def forbid_live_client(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Benchmark tests must never create a real Gemini client.")

    monkeypatch.setattr(genai, "Client", unexpected)


def test_stratified_slice_is_stable_and_matches_held_out_routes(warehouse, trained):
    scorer, _ = trained
    frame = load_labeled_frame(warehouse)
    held_out = frame.loc[frame["claim_timestamp"] >= TEST_START]
    # Batch predictions provide the route for the slice selection. The report test exercises
    # the serving path for the full held-out set.
    route_frame = scorer.predict_scores(held_out)
    example = scorer.score_claim(warehouse, held_out.iloc[0]["claim_id"])
    scores = [
        example.model_copy(update={"claim_id": claim_id, "escalate_to_llm": bool(escalated)})
        for claim_id, escalated in zip(held_out["claim_id"], route_frame["escalate_to_llm"], strict=True)
    ]
    selected = select_slice(warehouse, scores, held_out)
    assert selected == select_slice(warehouse, list(reversed(scores)), held_out.iloc[::-1])
    assert Counter(case.stratum for case in selected) == STRATA
    assert len({sample.claim_id for sample in selected}) == 24
    labels = held_out.set_index("claim_id")
    routes = dict(zip(held_out["claim_id"], route_frame["escalate_to_llm"], strict=True))
    for sample in selected:
        row = labels.loc[sample.claim_id]
        if sample.stratum in (LOW_RISK, VIP_DEFECT):
            assert row.is_abuse == 0
            assert not routes[sample.claim_id]
            claim, evidence, _ = read_claim_context(warehouse, sample.claim_id)
            hard = claim.is_vip and "confirmed a factory defect" in evidence.qc_note_text
            assert hard == (sample.stratum == VIP_DEFECT)
        else:
            assert row.is_abuse == 1
            assert row.typology == sample.stratum
            assert routes[sample.claim_id]


def test_all_five_guardrail_probes_catch_their_target(ring_context):
    claim, score, evidence, _ = ring_context
    probes = run_guardrail_probes(claim, score, evidence)
    assert {probe.claim_id: probe.caught for probe in probes} == {
        "PROBE-01": True, "PROBE-02": True, "PROBE-03": True, "PROBE-04": True, "PROBE-05": True,
    }


def test_unit_economics():
    result = run_eval.calculate_unit_economics(12.0, 0.203, 1000.0, 0.0015)
    assert result.hybrid_calls == pytest.approx(203)
    assert result.baseline_calls == 1000
    assert result.hybrid_latency_ms == pytest.approx(215.0)
    assert result.baseline_latency_ms == 1000.0
    assert result.hybrid_cost_usd == pytest.approx(0.3045)
    assert result.baseline_cost_usd == pytest.approx(1.5)
    assert result.cost_reduction == pytest.approx(0.797)
    assert result.call_reduction == pytest.approx(0.797)
    assert result.latency_reduction == pytest.approx(0.785)
    offline = run_eval.calculate_unit_economics(12.0, 0.203, None, None)
    assert offline.hybrid_cost_usd is None
    assert offline.latency_reduction is None
    assert run_eval.calculate_unit_economics(12.0, 0.0, 0.0, 0.0).cost_reduction is None


def test_offline_report_uses_real_pipeline(warehouse, trained, tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "never-use-this-key")
    scorer, evaluation = trained
    report = tmp_path / "results.md"
    store = CaseStore(tmp_path / "cases.db")
    run_eval.run_benchmark(warehouse, scorer, evaluation, store, output_path=report)
    body = report.read_text(encoding="utf-8")
    assert "**Offline mock**" in body
    assert "75.93% (41/54)" in body
    assert "100.00% (50/50)" in body
    assert "4/4), $0.0000 total" in body
    assert "100.00% (5/5)" in body
    assert "35.00% (7/20)" in body
    assert "| Estimated Gemini cost per 1,000 (USD) | N/A | N/A | N/A |" in body
    assert "| `R03512` | `wardrobing` | Expected `wardrobing`, got `novel_anomaly`." in body
    assert len(store.triaged_claim_ids()) == 24


def test_live_cli_orchestrates_paced_calls_and_reports_telemetry(warehouse, trained, tmp_path, monkeypatch, capsys):
    report = tmp_path / "live.md"
    repo = tmp_path / "fake-repo"
    repo.mkdir()
    (repo / ".env").write_text("GEMINI_API_KEY=test-key\nGEMINI_MODEL=ignored\n", encoding="utf-8")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(run_eval, "ROOT", repo)
    monkeypatch.setattr(run_eval, "generate_database", lambda _: warehouse)
    monkeypatch.setattr(run_eval, "train_scorer", lambda _: trained)
    events = []

    class FakeGemini:
        def __init__(self, *, model_name, api_key, retry_delay_floor):
            assert model_name == DEFAULT_GEMINI_MODEL
            assert api_key == "test-key"
            assert retry_delay_floor == 5.0
            self.model_name = model_name

        def preflight(self):
            events.append(("preflight", None))

        def investigate(self, claim, score, evidence, policies):
            events.append(("review", (claim.claim_id, score.escalate_to_llm)))
            brief, _ = MockClaimInvestigator().investigate(claim, score, evidence, policies)
            if not score.escalate_to_llm:
                brief.recommended_action = "deny_claim"
            brief.evidence_citations.append(EvidenceCitation(source_id="QC:invented", snippet="Fake."))
            telemetry = LLMTelemetry(
                llm_called=True, model_name=self.model_name, attempts=1, llm_ms=1000.0,
                prompt_tokens=1000, output_tokens=100, estimated_cost_usd=0.00055,
            )
            return brief, telemetry

        def close(self):
            events.append(("close", None))

    monkeypatch.setattr(run_eval, "GeminiClaimInvestigator", FakeGemini)
    monkeypatch.setattr(run_eval, "sleep", lambda seconds: events.append(("pause", seconds)))
    run_eval.main(["--live", "--delay", "5.0", "--output", str(report)])
    assert [event for event, _ in events] == ["preflight", "review", *["pause", "review"] * 19, "close"]
    assert all(seconds == 5.0 for event, seconds in events if event == "pause")
    assert sum(escalated for event, payload in events if event == "review" for _, escalated in [payload]) == 16
    body = report.read_text(encoding="utf-8")
    assert "**Live Gemini (`gemini-3.5-flash-lite`)**" in body
    assert "50.00% (20/40)" in body
    assert "| Citation ID grounding after guardrail | 100.00% (20/20) |" in body
    assert "| Estimated Gemini cost per 1,000 (USD) | $0.1118 | $0.5500 | 79.6703% |" in body
    assert "| VIP non-denial | 100.00% (4/4) |" in body
    assert "Changed action from `deny_claim` to `hold_for_fraud_review`." in body
    assert "Stripped IDs `QC:invented`." in body
    progress = capsys.readouterr().out
    assert "[01/20]" in progress and "[20/20]" in progress
    assert "-> running" in progress
    assert "-> ok | 1000ms | 1100 tok | attempts=1" in progress
    assert progress.count("-> bypassed Gemini") == 4


@pytest.mark.parametrize(("error", "hint"), [
    ("Gemini DNS lookup failed (getaddrinfo).", "Check your connection and DNS"),
    ("Gemini TLS error (UNEXPECTED_EOF_WHILE_READING).", "trusted certificates"),
    ("Gemini authentication or access failed (HTTP 401).", "Check GEMINI_API_KEY"),
])
def test_live_preflight_exits_before_benchmark(error, hint, tmp_path, monkeypatch, capsys):
    report = tmp_path / "results.md"
    report.write_text("Previous report", encoding="utf-8")
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    events = []

    class FakeGemini:
        def preflight(self):
            events.append("preflight")
            return error

        def close(self):
            events.append("close")

    def unexpected(*args):
        pytest.fail("Preflight should stop before database generation or scoring.")

    monkeypatch.setattr(run_eval, "GeminiClaimInvestigator", lambda **kwargs: FakeGemini())
    monkeypatch.setattr(run_eval, "generate_database", unexpected)
    with pytest.raises(SystemExit) as exc:
        run_eval.main(["--live", "--output", str(report)])
    assert exc.value.code == 1
    assert events == ["preflight", "close"]
    assert report.read_text(encoding="utf-8") == "Previous report"
    assert not (tmp_path / "storage").exists()
    stderr = capsys.readouterr().err
    assert error in stderr and hint in stderr and "--no-preflight" in stderr


@pytest.fixture
def small_live_run(warehouse, trained, tmp_path, monkeypatch):
    monkeypatch.setattr(run_eval, "ROOT", tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(run_eval, "generate_database", lambda _: warehouse)
    monkeypatch.setattr(run_eval, "train_scorer", lambda _: trained)

    def select_three(*args):
        samples = select_slice(*args)
        return [samples[0], *[sample for sample in samples if sample.stratum == VIP_DEFECT][:3]]

    monkeypatch.setattr(run_eval, "select_slice", select_three)
    output = tmp_path / "results.md"
    cache = tmp_path / "storage" / "live_eval_cache.json"
    return ["--live", "--no-preflight", "--delay", "0", "--output", str(output)], output, cache


def _live_failure():
    return None, LLMTelemetry(
        llm_called=True, model_name=DEFAULT_GEMINI_MODEL, attempts=3,
        error_message="Gemini request failed (HTTP 503).",
    )


def test_live_checkpoint_survives_interruption_and_resume(small_live_run, monkeypatch, capsys):
    args, report, cache_path = small_live_run
    calls = []
    interrupted = True

    class FakeGemini:
        model_name = DEFAULT_GEMINI_MODEL

        def investigate(self, claim, score, evidence, policies):
            calls.append(claim.claim_id)
            if interrupted and len(calls) > 1:
                checkpoint = run_eval.LiveEvalCheckpoint.load(cache_path, self.model_name)
                assert list(checkpoint.cases) == calls[:-1]
                if len(calls) == 2:
                    return _live_failure()
                raise KeyboardInterrupt
            return MockClaimInvestigator().investigate(claim, score, evidence, policies)

        def close(self):
            pass

    monkeypatch.setattr(run_eval, "GeminiClaimInvestigator", lambda **kwargs: FakeGemini())
    with pytest.raises(KeyboardInterrupt):
        run_eval.main(args)
    assert not report.exists()
    success, failed, missing = calls
    interrupted = False
    calls.clear()
    run_eval.main([*args, "--resume"])
    assert calls == [failed, missing]
    assert report.exists()
    assert f"{success} ({VIP_DEFECT}) -> ok (cached)" in capsys.readouterr().out
    checkpoint = run_eval.LiveEvalCheckpoint.load(cache_path, DEFAULT_GEMINI_MODEL)
    assert all(case.brief is not None for case in checkpoint.cases.values())
    calls.clear()
    run_eval.main([*args, "--resume", "--clear-cache"])
    assert calls == [success, failed, missing]


@pytest.mark.parametrize("force_write", [False, True])
def test_live_zero_briefs_protects_existing_report(small_live_run, force_write, monkeypatch, capsys):
    args, output, cache_path = small_live_run
    output.write_text("Previous report", encoding="utf-8")

    class FakeGemini:
        model_name = DEFAULT_GEMINI_MODEL

        def investigate(self, *args):
            return _live_failure()

        def close(self):
            pass

    monkeypatch.setattr(run_eval, "GeminiClaimInvestigator", lambda **kwargs: FakeGemini())
    if force_write:
        run_eval.main([*args, "--force-write"])
        assert "0.00% (0/3)" in output.read_text(encoding="utf-8")
    else:
        with pytest.raises(SystemExit) as exc:
            run_eval.main(args)
        assert exc.value.code == 1
        assert output.read_text(encoding="utf-8") == "Previous report"
    checkpoint = run_eval.LiveEvalCheckpoint.load(cache_path, DEFAULT_GEMINI_MODEL)
    assert len(checkpoint.cases) == 3 and all(case.brief is None for case in checkpoint.cases.values())
    out, err = capsys.readouterr()
    assert "0 valid briefs out of 3 reviews" in err and "HTTP 503" in err
    assert out.count("-> FAILED (Gemini request failed (HTTP 503).)") == 3
