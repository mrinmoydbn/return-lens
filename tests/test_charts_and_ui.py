from datetime import UTC, datetime

import httpx
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from return_lens import ui
from return_lens.api import QueueItem, create_app
from return_lens.charts import CORAL, TEAL, build_risk_overview_chart, build_shap_driver_chart
from return_lens.investigator import MockClaimInvestigator
from return_lens.pipeline import ReturnTriagePipeline
from return_lens.schemas import FeatureContribution
from return_lens.storage import CaseStore


def _queue_item(claim_id, probability, anomaly, escalated):
    return QueueItem(
        claim_id=claim_id, claim_timestamp=datetime(2026, 9, 1, tzinfo=UTC),
        fraud_probability=probability, anomaly_score=anomaly,
        risk_tier="medium" if escalated else "low",
        escalate_to_llm=escalated, already_triaged=False,
    )


def test_shap_chart_displays_five_signed_drivers_with_exact_hover_values():
    drivers = [
        FeatureContribution(
            feature=f"feature_{index}", value=0.01234567891234567, contribution=value,
            direction="increases_risk" if value >= 0 else "decreases_risk",
        )
        for index, value in enumerate([0.0, -1.234567891234567, 3.0, -4.0, 2.0, 1.0])
    ]
    chart = build_shap_driver_chart(drivers)
    trace = chart.data[0]
    assert trace.orientation == "h"
    assert tuple(trace.y) == ("feature_3", "feature_2", "feature_4", "feature_1", "feature_5")
    assert tuple(trace.x) == (-4.0, 3.0, 2.0, -1.234567891234567, 1.0)
    assert tuple(trace.marker.color) == (TEAL, CORAL, CORAL, TEAL, CORAL)
    assert list(trace.customdata[3]) == ["0.01234567891234567", "-1.234567891234567"]
    assert "Raw value: %{customdata[0]}" in trace.hovertemplate
    assert build_shap_driver_chart([drivers[0]]).data[0].x[0] == 0
    assert build_shap_driver_chart([]) is None


def test_risk_overview_separates_routes_and_uses_serving_thresholds():
    items = [
        _queue_item("R1", 0, 0, False),
        _queue_item("R2", 0.4, 0.2, True),
        _queue_item("R3", 0.1, 0.7, True),
    ]
    chart = build_risk_overview_chart(items, escalation_prob_threshold=0.4, anomaly_threshold=0.7)
    bypass, escalate = chart.data
    assert tuple(bypass.text) == ("R1",)
    assert tuple(escalate.text) == ("R2", "R3")
    assert tuple(escalate.x) == (0.4, 0.1)
    assert tuple(escalate.y) == (0.2, 0.7)
    assert bypass.marker.symbol != escalate.marker.symbol
    fraud_gate, anomaly_gate = chart.layout.shapes
    assert fraud_gate.x0 == fraud_gate.x1 == 0.4
    assert anomaly_gate.y0 == anomaly_gate.y1 == 0.7
    assert fraud_gate.line.dash == anomaly_gate.line.dash == "dash"


def test_risk_overview_empty_queue_keeps_default_gates():
    chart = build_risk_overview_chart([])
    assert all(len(trace.x) == 0 for trace in chart.data)
    assert chart.layout.shapes[0].x0 == 0.35
    assert chart.layout.shapes[1].y0 == 0.65


def test_ui_formatting():
    assert ui.format_inr(12495.5) == "₹12,495.50"
    assert ui.format_cost(0) == "$0.0000"
    assert ui.format_cost(0.00125) == "$0.0013"
    assert ui.format_label("hold_for_fraud_review") == "Hold for fraud review"


def test_ui_runs_triage_reopens_exact_audit_and_saves_decision(monkeypatch, warehouse, trained, tmp_path):
    store = CaseStore(tmp_path / "cases.db")
    pipeline = ReturnTriagePipeline(warehouse, trained[0], MockClaimInvestigator(), store)
    real_client = httpx.Client
    with TestClient(create_app(pipeline)) as backend:
        def forward(request):
            response = backend.request(
                request.method, request.url.raw_path.decode(), headers=request.headers,
                content=request.content,
            )
            return httpx.Response(
                response.status_code, content=response.content, headers=dict(response.headers),
            )

        monkeypatch.setattr(ui.httpx, "Client", lambda **kwargs: real_client(
            transport=httpx.MockTransport(forward), **kwargs,
        ))
        app = AppTest.from_file(ui.__file__, default_timeout=20).run()
        assert not app.exception
        assert any(element.value == "Investigator · Mock (offline)" for element in app.sidebar.text)
        tiers = app.dataframe[0].value["Risk"].tolist()
        assert len(tiers) == 50 and tiers[0] == "HIGH"
        assert set(tiers) <= {"HIGH", "MEDIUM"}
        assert {metric.label: metric.value for metric in app.metric} == {
            "Matching claims": "546",
            "Auto-approve": "435 · 79.7%",
            "Escalate": "111",
            "Est. LLM calls avoided": "435",
        }
        assert any("Showing top 50 highest-risk of 546 matching claims" in item.value for item in app.caption)
        app.sidebar.selectbox[0].select("low").run()
        assert set(app.dataframe[0].value["Risk"]) == {"LOW"}
        assert next(metric.value for metric in app.metric if metric.label == "Auto-approve") == "435 · 100.0%"

        app.sidebar.button(key="preset_R03455").click().run()
        next(button for button in app.button if button.label == "Run Triage").click().run()
        assert not app.exception
        assert any("LLM bypassed" in element.value for element in app.success)
        bypass = store.get_by_claim_id("R03455")
        assert bypass and not bypass.telemetry.llm_called
        assert "approve_refund" in [select.value for select in app.selectbox]

        app.checkbox(key="force_review").check().run()
        next(button for button in app.button if button.label == "Run Triage").click().run()
        assert not app.exception
        forced = store.get_by_claim_id("R03455")
        assert forced and forced.telemetry.llm_called and forced.case_id != bypass.case_id
        assert any("guardrails passed" in element.value for element in app.success)
        assert any(element.value.startswith("QC:") for element in app.text)

        audit_select = next(select for select in app.sidebar.selectbox if select.label == "Audited run")
        audit_select.select(bypass.case_id).run()
        next(button for button in app.sidebar.button if button.label == "Open audited run").click().run()
        next(select for select in app.selectbox if select.label == "Final decision").select("request_evidence")
        next(field for field in app.text_area if field.label == "Analyst note").input("Verify handoff.")
        next(button for button in app.button if button.label == "Save Analyst Decision").click().run()
        assert not app.exception
        decision = store.get_by_case_id(bypass.case_id).analyst_decision
        assert decision and decision.decision == "request_evidence" and decision.analyst_note == "Verify handoff."
        assert any(decision.decided_at in element.value for element in app.success)
        assert store.get_by_claim_id("R03455").analyst_decision is None
        assert backend.post("/cases/R03457/decision", json={
            "case_id": bypass.case_id, "decision": "deny_claim", "analyst_note": "",
        }).status_code == 404


def test_ui_shows_startup_command_on_connection_error(monkeypatch):
    monkeypatch.setenv("RETURN_LENS_API_URL", "http://external-api.test:8000")

    def unreachable(request):
        raise httpx.ConnectError("Connection refused", request=request)

    real_client = httpx.Client
    monkeypatch.setattr(ui.httpx, "Client", lambda **kwargs: real_client(
        transport=httpx.MockTransport(unreachable), **kwargs,
    ))
    app = AppTest.from_file(ui.__file__).run()
    assert not app.exception
    assert "Could not reach" in app.error[0].value
    assert app.code[0].value == ui.START_BACKEND
