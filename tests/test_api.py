from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from return_lens.api import create_app
from return_lens.investigator import GeminiClaimInvestigator, MockClaimInvestigator
from return_lens.pipeline import ReturnTriagePipeline
from return_lens.scorer import save_artifacts
from return_lens.storage import CaseStore


@pytest.fixture
def backend(warehouse, trained, tmp_path):
    investigator = Mock(spec=MockClaimInvestigator, wraps=MockClaimInvestigator())
    investigator.model_name = "mock"
    store = CaseStore(tmp_path / "storage" / "cases.db")
    pipeline = ReturnTriagePipeline(warehouse, trained[0], investigator, store)
    with TestClient(create_app(pipeline)) as client:
        yield client, investigator, store


def test_health_and_queue_filters_and_pagination(backend):
    client, investigator, _ = backend
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json() == {
        "warehouse_ready": True, "artifacts_ready": True, "case_store_ready": True,
        "model_name": "mock", "escalation_prob_threshold": 0.35, "anomaly_threshold": 0.65,
    }
    recent = client.get("/queue", params={"limit": 1}).json()
    assert recent["total"] == 546 and len(recent["items"]) == 1
    high = client.get("/queue", params={"risk_tier": "high", "limit": 2}).json()
    next_high = client.get("/queue", params={"risk_tier": "high", "limit": 1, "offset": 1}).json()
    assert 2 <= high["total"] < recent["total"]
    assert high["total_matching"] == next_high["total_matching"] == high["total"]
    assert high["auto_approve_count"] == next_high["auto_approve_count"] == 0
    assert high["escalate_count"] == next_high["escalate_count"] == high["total_matching"]
    assert all(row["risk_tier"] == "high" and not row["already_triaged"] for row in high["items"])
    assert next_high["items"] == high["items"][1:]
    claim_id = high["items"][0]["claim_id"]
    assert client.post(f"/triage/{claim_id}").status_code == 200
    updated = client.get("/queue", params={"risk_tier": "high", "limit": 1}).json()
    assert updated["items"][0]["already_triaged"]
    assert updated["items"][0]["claim_id"] == claim_id
    assert client.get("/queue", params={"risk_tier": "critical"}).status_code == 422
    assert client.get("/queue", params={"limit": 0}).status_code == 422
    investigator.investigate.assert_called_once()


def test_queue_summary_counts_all_matches_before_pagination(backend):
    client, investigator, _ = backend
    response = client.get("/queue", params={"prioritize": True, "limit": 50})
    assert response.status_code == 200
    queue = response.json()
    summary = {"total_matching": 546, "auto_approve_count": 435, "escalate_count": 111}
    assert {key: queue[key] for key in summary} == summary
    assert len(queue["items"]) == 50
    assert all(item["escalate_to_llm"] for item in queue["items"])
    tiers = [item["risk_tier"] for item in queue["items"]]
    assert tiers[0] == "high" and tiers == sorted(tiers)

    past_end = client.get("/queue", params={"offset": 546, "limit": 1}).json()
    assert past_end["items"] == []
    assert {key: past_end[key] for key in summary} == summary
    investigator.investigate.assert_not_called()


def test_low_risk_bypass_and_force(backend):
    client, investigator, store = backend
    response = client.post("/triage/R03455")
    assert response.status_code == 200
    result = response.json()
    assert result["ml_score"]["risk_tier"] == "low"
    assert result["final_recommended_action"] == "approve_refund"
    assert result["brief"] is None and result["guardrail"] is None
    assert result["telemetry"]["llm_called"] is False
    assert result["telemetry"]["estimated_cost_usd"] == 0.0
    investigator.investigate.assert_not_called()
    assert store.get_by_case_id(result["case_id"]).model_dump(mode="json") == result
    forced = client.post("/triage/R03455", json={"force_llm": True}).json()
    assert forced["telemetry"]["llm_called"]
    assert forced["case_id"] != result["case_id"]
    investigator.investigate.assert_called_once()
    assert [r["case_id"] for r in client.get("/cases").json()] == [forced["case_id"], result["case_id"]]
    assert client.get("/cases/R03455").json() == forced


@pytest.mark.parametrize(("claim_id", "kind", "tier"), [
    ("R03457", "false_non_delivery_ring", "high"),
    ("R03705", "novel_anomaly", "medium"),
])
def test_escalated_case_and_analyst_decision(backend, claim_id, kind, tier):
    client, investigator, store = backend
    response = client.post(f"/triage/{claim_id}", json={"force_llm": False})
    assert response.status_code == 200
    case = response.json()
    investigator.investigate.assert_called_once()
    assert case["ml_score"]["risk_tier"] == tier
    assert case["telemetry"]["llm_called"] is True
    assert case["brief"]["suspected_typology"] == kind
    assert case["brief"]["evidence_citations"]
    assert case["guardrail"]["passed"]
    assert case["guardrail"]["invalid_citations_removed"] == []
    reopened = CaseStore(store.db_path)
    assert reopened.get_by_claim_id(claim_id).model_dump(mode="json") == case
    assert client.get(f"/cases/{claim_id}").json() == case

    body = {"decision": "request_evidence", "analyst_note": "Please verify handoff records."}
    response = client.post(f"/cases/{claim_id}/decision", json=body)
    assert response.status_code == 200
    with_decision = response.json()
    assert with_decision["analyst_decision"] == {
        **body, "decided_at": with_decision["analyst_decision"]["decided_at"],
    }
    assert with_decision["final_recommended_action"] == case["final_recommended_action"]
    assert client.get("/cases", params={"limit": 1}).json() == [with_decision]
    assert reopened.get_by_case_id(case["case_id"]).model_dump(mode="json") == with_decision


def test_unknown_claim_case_and_invalid_bodies(backend):
    client, investigator, _ = backend
    assert client.post("/triage/missing").status_code == 404
    assert client.get("/cases/missing").status_code == 404
    assert client.post("/cases/missing/decision", json={
        "decision": "approve_refund", "analyst_note": "",
    }).status_code == 404
    assert client.post("/triage/R03455", json={"force_llm": "true"}).status_code == 422
    assert client.post("/cases/R03455/decision", json={"decision": "unknown", "analyst_note": ""}).status_code == 422
    assert not client.get("/cases").json()
    investigator.investigate.assert_not_called()


def test_failed_investigation_is_audited_for_review(warehouse, trained, tmp_path):
    store = CaseStore(tmp_path / "cases.db")
    pipeline = ReturnTriagePipeline(warehouse, trained[0], GeminiClaimInvestigator(api_key=""), store)
    with TestClient(create_app(pipeline)) as client:
        response = client.post("/triage/R03705")
        assert response.status_code == 200
        case = response.json()
        assert case["final_recommended_action"] == "hold_for_fraud_review"
        assert case["brief"] is None and case["telemetry"]["error_message"]
        assert case["telemetry"]["attempts"] == 0
        assert client.get("/cases/R03705").json() == case


def test_startup_loads_configured_resources_and_reports_missing_artifact(monkeypatch, warehouse, trained, tmp_path):
    model_dir = tmp_path / "models"
    store_path = tmp_path / "storage" / "cases.db"
    monkeypatch.setenv("DATABASE_PATH", str(warehouse))
    monkeypatch.setenv("CASE_STORE_PATH", str(store_path))
    monkeypatch.setenv("MODEL_DIR", str(model_dir))
    monkeypatch.setenv("INVESTIGATOR_MODE", "mock")
    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 503
        assert health.json()["artifacts_ready"] is False
        assert client.get("/queue").status_code == 503
    save_artifacts(model_dir, *trained)
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        assert client.post("/triage/R03457").status_code == 200
    assert CaseStore(store_path).get_by_claim_id("R03457") is not None
