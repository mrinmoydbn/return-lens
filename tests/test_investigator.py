import errno
import json
import socket
import ssl
from unittest.mock import Mock

import httpx2
import pytest
from google.genai import errors, types

from return_lens.guardrail import validate_brief_with_guardrail
from return_lens.investigator import DEFAULT_GEMINI_MODEL, GeminiClaimInvestigator, MockClaimInvestigator
from return_lens.schemas import EvidenceCitation, InvestigationBrief


def _response(brief_text):
    response = Mock(text=brief_text)
    response.usage_metadata = types.GenerateContentResponseUsageMetadata(
        prompt_token_count=1000, candidates_token_count=75, thoughts_token_count=25,
    )
    return response


def test_gemini_structured_output_context_and_cost(ring_context):
    claim, score, evidence, policies = ring_context
    expected, _ = MockClaimInvestigator().investigate(*ring_context)
    client = Mock()
    client.models.generate_content.return_value = _response(expected.model_dump_json())
    investigator = GeminiClaimInvestigator(client=client, model_name=DEFAULT_GEMINI_MODEL)
    brief, telemetry = investigator.investigate(*ring_context)
    args = client.models.generate_content.call_args.kwargs
    assert args["model"] == DEFAULT_GEMINI_MODEL
    config = args["config"]
    assert config.response_json_schema == InvestigationBrief.model_json_schema()
    assert config.response_mime_type == "application/json"
    assert config.response_schema is None
    assert "Never accuse the customer" in config.system_instruction
    prompt = json.loads(args["contents"])
    assert set(prompt) == {"claim", "ml_score", "stage_1_triggers", "sources", "allowed_citation_ids"}
    assert not {"is_abuse", "typology", "customer_id", "shipping_address_hash"} & prompt["claim"].keys()
    expected_ids = {
        *(f"SHAP:{item.feature}" for item in score.top_drivers[:5]),
        *(f"POLICY:{rule.policy_id}" for rule in policies),
        f"TICKET:{evidence.customer_ticket_id}", f"QC:{evidence.qc_note_id}",
        f"COURIER:{evidence.courier_event_id}",
    }
    assert set(prompt["sources"]) == expected_ids
    allowed_ids = prompt["allowed_citation_ids"]
    assert allowed_ids == list(prompt["sources"])
    malformed_ids = [f"TICKETS:{evidence.customer_ticket_id}", evidence.qc_note_id]
    citation_probe = expected.model_copy(update={
        "evidence_citations": [
            EvidenceCitation(source_id=source_id, snippet="Citation ID probe.")
            for source_id in [*allowed_ids, *malformed_ids]
        ],
    })
    checked, audit = validate_brief_with_guardrail(citation_probe, *ring_context)
    assert [citation.source_id for citation in checked.evidence_citations] == allowed_ids
    assert audit.invalid_citations_removed == malformed_ids
    assert prompt["claim"]["claim_id"] == claim.claim_id
    assert brief == expected and telemetry.error_message is None
    assert telemetry.prompt_tokens == 1000 and telemetry.output_tokens == 100
    assert telemetry.estimated_cost_usd == pytest.approx(0.00055)


@pytest.mark.parametrize(("reasons", "probability", "anomaly", "supervised", "unsupervised"), [
    (["fraud_probability_threshold"], 0.8, 0.2, True, False),
    (["anomaly_score_threshold"], 0.1, 0.9, False, True),
    (["fraud_probability_threshold", "anomaly_score_threshold"], 0.8, 0.9, True, True),
    ([], 0.1, 0.2, False, False),
])
def test_gemini_payload_exposes_stage_1_triggers(
    ring_context, reasons, probability, anomaly, supervised, unsupervised,
):
    claim, score, evidence, policies = ring_context
    score = score.model_copy(update={
        "escalate_to_llm": bool(reasons),
        "escalation_reasons": reasons,
        "fraud_probability": probability,
        "anomaly_score": anomaly,
    })
    expected, _ = MockClaimInvestigator().investigate(claim, score, evidence, policies)
    client = Mock()
    client.models.generate_content.return_value = _response(expected.model_dump_json())

    GeminiClaimInvestigator(client=client).investigate(claim, score, evidence, policies)

    prompt = json.loads(client.models.generate_content.call_args.kwargs["contents"])
    assert prompt["stage_1_triggers"] == {
        "supervised_threshold_triggered": supervised,
        "anomaly_threshold_triggered": unsupervised,
    }
    assert prompt["ml_score"] == score.model_dump(exclude={"top_drivers", "scoring_ms"})


@pytest.mark.parametrize("status", [400, 401, 403, 429, 503, 504])
def test_http_retry_policy_and_sanitized_errors(monkeypatch, ring_context, status):
    api_key = "secret-key-used-only-by-this-test"
    error_cls = errors.ClientError if status < 500 else errors.ServerError
    client = Mock()
    client.models.generate_content.side_effect = error_cls(status, {"message": api_key})
    backoff = Mock()
    monkeypatch.setattr("return_lens.investigator.sleep", backoff)
    monkeypatch.setattr("return_lens.investigator.uniform", lambda low, high: high)
    investigator = GeminiClaimInvestigator(client=client, api_key=api_key)
    brief, telemetry = investigator.investigate(*ring_context)
    attempts = 3 if status in (429, 503, 504) else 1
    assert brief is None and telemetry.llm_called
    assert client.models.generate_content.call_count == telemetry.attempts == attempts
    assert [call.args for call in backoff.call_args_list] == ([(0.375,), (0.75,)] if attempts == 3 else [])
    category = "authentication or access failed" if status in (401, 403) else "request failed"
    assert telemetry.error_message == f"Gemini {category} (HTTP {status})."
    assert api_key not in telemetry.model_dump_json()


def test_owned_transport_reconnects_before_retry(monkeypatch, ring_context):
    expected, _ = MockClaimInvestigator().investigate(*ring_context)
    old, fresh = Mock(), Mock()
    old.models.generate_content.side_effect = httpx2.ConnectError(
        "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol"
    )

    def construct(**kwargs):
        if factory.call_count == 1:
            return old
        old.close.assert_called_once()
        return fresh

    factory = Mock(side_effect=construct)
    fresh.models.generate_content.return_value = _response(expected.model_dump_json())
    monkeypatch.setattr("return_lens.investigator.genai.Client", factory)
    monkeypatch.setattr("return_lens.investigator.sleep", Mock())
    monkeypatch.setenv("GEMINI_FORCE_IPV4", "0")
    investigator = GeminiClaimInvestigator(api_key="test-key")
    try:
        brief, telemetry = investigator.investigate(*ring_context)
        assert brief == expected and telemetry.error_message is None
        assert telemetry.attempts == factory.call_count == 2
        old.models.generate_content.assert_called_once()
        fresh.models.generate_content.assert_called_once()
    finally:
        investigator.close()
    fresh.close.assert_called_once()


@pytest.mark.parametrize(("failure", "category", "attempts"), [
    (httpx2.ConnectError("private detail"), "network error (ConnectError)", 3),
    (httpx2.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING]"), "TLS error (UNEXPECTED_EOF_WHILE_READING)", 3),
    (httpx2.ConnectError("[Errno 11001] getaddrinfo failed"), "DNS lookup failed (getaddrinfo)", 3),
    (httpx2.ReadTimeout("private detail"), "network error (ReadTimeout)", 3),
    (httpx2.WriteTimeout("private detail"), "network error (WriteTimeout)", 3),
    (httpx2.RemoteProtocolError("private detail"), "network error (RemoteProtocolError)", 3),
    (ssl.SSLError("private detail"), "TLS error", 3),
    (TimeoutError("private detail"), "network error (TimeoutError)", 3),
    (OSError(errno.ENETUNREACH, "private detail"), "network error (OSError)", 3),
    (socket.gaierror("private detail"), "DNS lookup failed (getaddrinfo)", 3),
    (ssl.SSLCertVerificationError("private detail"), "TLS certificate verification failed", 1),
    (PermissionError("private detail"), "request could not be completed", 1),
])
def test_transport_errors_are_classified_without_leaking_details(monkeypatch, ring_context, failure, category, attempts):
    client = Mock()
    client.models.generate_content.side_effect = failure
    monkeypatch.setattr("return_lens.investigator.sleep", Mock())
    investigator = GeminiClaimInvestigator(client=client)
    brief, telemetry = investigator.investigate(*ring_context)
    assert brief is None
    assert telemetry.attempts == client.models.generate_content.call_count == attempts
    assert telemetry.error_message == f"Gemini {category}."
    investigator.close()
    client.close.assert_not_called()


def test_preflight_uses_ipv4_transport_with_one_short_attempt(monkeypatch):
    connect = Mock(side_effect=socket.gaierror(11001, "getaddrinfo failed"))
    monkeypatch.setattr(socket, "create_connection", connect)
    monkeypatch.setenv("GEMINI_FORCE_IPV4", "1")
    monkeypatch.setenv("GOOGLE_GENAI_HTTP_CLIENT", "httpx2")
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://generativelanguage.googleapis.com")
    investigator = GeminiClaimInvestigator(api_key="test-key")
    try:
        assert investigator.preflight() == "Gemini DNS lookup failed (getaddrinfo)."
    finally:
        investigator.close()
    connect.assert_called_once()
    address, timeout = connect.call_args.args
    assert address == ("generativelanguage.googleapis.com", 443)
    assert timeout == 5.0
    assert connect.call_args.kwargs["source_address"] == ("0.0.0.0", 0)


def test_rejects_invalid_response_and_keeps_usage(ring_context):
    expected, _ = MockClaimInvestigator().investigate(*ring_context)
    payload = expected.model_dump()
    payload["unexpected_field"] = "hidden"
    client = Mock()
    client.models.generate_content.return_value = _response(json.dumps(payload))
    investigator = GeminiClaimInvestigator(client=client, model_name=DEFAULT_GEMINI_MODEL)
    brief, telemetry = investigator.investigate(*ring_context)
    assert brief is None and telemetry.attempts == 1
    assert telemetry.error_message == "Gemini returned an invalid investigation brief."
    assert telemetry.estimated_cost_usd > 0
