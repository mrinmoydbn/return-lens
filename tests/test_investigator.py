import json
from unittest.mock import Mock

import pytest
from google.genai import errors, types

from return_lens.investigator import DEFAULT_GEMINI_MODEL, GeminiClaimInvestigator, MockClaimInvestigator
from return_lens.schemas import InvestigationBrief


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
    assert set(prompt) == {"claim", "ml_score", "sources"}
    assert not {"is_abuse", "typology", "customer_id", "shipping_address_hash"} & prompt["claim"].keys()
    assert set(prompt["sources"]) == {
        *(f"SHAP:{item.feature}" for item in score.top_drivers),
        *(f"POLICY:{rule.policy_id}" for rule in policies),
        f"TICKET:{evidence.customer_ticket_id}", f"QC:{evidence.qc_note_id}",
        f"COURIER:{evidence.courier_event_id}",
    }
    assert prompt["claim"]["claim_id"] == claim.claim_id
    assert brief == expected and telemetry.error_message is None
    assert telemetry.prompt_tokens == 1000 and telemetry.output_tokens == 100
    assert telemetry.estimated_cost_usd == pytest.approx(0.00055)


@pytest.mark.parametrize("status", [400, 401, 403, 429, 503, 504])
def test_http_retry_policy_and_sanitized_errors(monkeypatch, ring_context, status):
    api_key = "secret-key-used-only-by-this-test"
    error_cls = errors.ClientError if status < 500 else errors.ServerError
    client = Mock()
    client.models.generate_content.side_effect = error_cls(status, {"message": api_key})
    backoff = Mock()
    monkeypatch.setattr("return_lens.investigator.sleep", backoff)
    investigator = GeminiClaimInvestigator(client=client, api_key=api_key)
    brief, telemetry = investigator.investigate(*ring_context)
    attempts = 3 if status in (429, 503, 504) else 1
    assert brief is None and telemetry.llm_called
    assert client.models.generate_content.call_count == telemetry.attempts == attempts
    assert [call.args for call in backoff.call_args_list] == ([(0.25,), (0.5,)] if attempts == 3 else [])
    assert telemetry.error_message == f"Gemini request failed (HTTP {status})."
    assert api_key not in telemetry.model_dump_json()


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
