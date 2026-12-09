"""Streamlit analyst console backed by the Return Lens HTTP API."""

import os
import threading
import time
from pickle import UnpicklingError
from typing import TypeVar, get_args
from urllib.parse import quote

import httpx
import streamlit as st
import uvicorn
from dotenv import load_dotenv
from pydantic import BaseModel, TypeAdapter, ValidationError

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from return_lens.api import ROOT, HealthResponse, QueueResponse, create_app
from return_lens.charts import build_risk_overview_chart, build_shap_driver_chart
from return_lens.dataset import generate_database
from return_lens.investigator import tagged_evidence
from return_lens.schemas import Action, TriageCaseResponse
from return_lens.scorer import (
    DEFAULT_ANOMALY_THRESHOLD,
    DEFAULT_PROB_THRESHOLD,
    load_scorer,
    save_artifacts,
    train_scorer,
)

API_URL = "http://127.0.0.1:8000"
START_BACKEND = r".\.venv\Scripts\python.exe -m uvicorn return_lens.api:app --app-dir src --env-file .env --host 127.0.0.1 --port 8000"
PRESETS = {
    "R03455": "Auto-Approve",
    "R03457": "Known Ring",
    "R03705": "Novel Anomaly",
}
ACTIONS = get_args(Action)
RECENT_CASES = TypeAdapter(list[TriageCaseResponse])
Model = TypeVar("Model", bound=BaseModel)


def _backend_reachable(client: httpx.Client, timeout: float = 1.0) -> bool:
    try:
        # A 503 still means an API owns the port. The workspace shows its readiness report.
        client.get("/health", timeout=timeout)
    except httpx.RequestError:
        return False
    return True


@st.cache_resource(show_spinner="Bootstrapping demo warehouse and Stage 1 models...")
def _ensure_embedded_backend(api_url: str) -> bool:
    with httpx.Client(base_url=api_url, timeout=1.0) as client:
        if _backend_reachable(client):
            return True
        if api_url != API_URL:
            return False

        load_dotenv(ROOT / ".env")
        if not os.getenv("GEMINI_API_KEY"):
            os.environ.setdefault("INVESTIGATOR_MODE", "mock")

        db_path = ROOT / os.getenv("DATABASE_PATH", "data/returns.db")
        model_dir = ROOT / os.getenv("MODEL_DIR", "artifacts")
        case_store_path = ROOT / os.getenv("CASE_STORE_PATH", "storage/cases.db")
        for directory in (db_path.parent, model_dir, case_store_path.parent):
            directory.mkdir(parents=True, exist_ok=True)

        if not db_path.exists():
            generate_database(db_path)
        try:
            load_scorer(model_dir)
        except (
            OSError, ValueError, TypeError, EOFError, ImportError, UnpicklingError,
            AttributeError, IndexError, KeyError,
        ):
            scorer, report = train_scorer(
                db_path,
                escalation_prob_threshold=float(os.getenv("ESCALATION_PROB_THRESHOLD", DEFAULT_PROB_THRESHOLD)),
                anomaly_threshold=float(os.getenv("ANOMALY_THRESHOLD", DEFAULT_ANOMALY_THRESHOLD)),
            )
            save_artifacts(model_dir, scorer, report)

        config = uvicorn.Config(create_app(), host="127.0.0.1", port=8000, log_level="warning")
        server = uvicorn.Server(config)
        server.install_signal_handlers = lambda: None
        threading.Thread(target=server.run, name="return-lens-api", daemon=True).start()

        deadline = time.monotonic() + 30.0
        while (remaining := deadline - time.monotonic()) > 0:
            if _backend_reachable(client, timeout=min(1.0, remaining)):
                return True
            time.sleep(0.25)
        return False


def format_label(value: str) -> str:
    return value.replace("_", " ").capitalize()


def format_inr(value: float) -> str:
    return f"₹{value:,.2f}"


def format_cost(value: float) -> str:
    return f"${value:.4f}"


def _get_json(client: httpx.Client, path: str, **params: str | int | bool) -> bytes:
    response = client.get(path, params=params)
    # Health returns its typed readiness report even when a resource is unavailable.
    if path != "/health" or response.status_code != 503:
        response.raise_for_status()
    return response.content


def _post(client: httpx.Client, path: str, body: dict, model: type[Model]) -> Model:
    response = client.post(path, json=body, timeout=httpx.Timeout(120.0, connect=5.0))
    response.raise_for_status()
    return model.model_validate_json(response.content)


def _show_error(error: httpx.HTTPError | ValidationError) -> None:
    if isinstance(error, httpx.TimeoutException):
        st.error("The backend request timed out. Refresh recent audited runs before retrying triage.")
    elif isinstance(error, httpx.RequestError):
        st.error("Could not reach the Return Lens API. Start FastAPI from the repository root.")
        st.code(START_BACKEND, language="powershell")
    elif isinstance(error, httpx.HTTPStatusError):
        st.error(f"The API returned HTTP {error.response.status_code} for {error.request.url.path}.")
    else:
        st.error("The API returned data in an unexpected format. Check that FastAPI and Streamlit use the same checkout.")


def _select_claim(claim_id: str, case: TriageCaseResponse | None = None, *, external: bool = False) -> None:
    st.session_state.selected_claim = claim_id
    st.session_state.active_case = case
    st.session_state.pop("force_review", None)
    if external:
        st.session_state.queue_revision = st.session_state.get("queue_revision", 0) + 1


def _sidebar(health: HealthResponse, cases: list[TriageCaseResponse]) -> tuple[str, int]:
    with st.sidebar:
        st.header("Queue controls")
        tier = st.selectbox("Risk tier", ("All", "high", "medium", "low"))
        limit = st.selectbox("Row limit", (25, 50, 100, 200), index=1)
        st.button("Refresh queue and audits", width="stretch")

        st.subheader("System status")
        st.success("Backend ready")
        st.text(f"Model · {health.model_name}")
        mode = "Mock (offline)" if health.model_name == "mock" else "Gemini"
        st.text(f"Investigator · {mode}")
        st.text(f"Fraud threshold · {health.escalation_prob_threshold:.2%}")
        st.text(f"Anomaly threshold · {health.anomaly_threshold:.3f}")

        st.subheader("Demo claims")
        for claim_id, label in PRESETS.items():
            st.button(
                f"{claim_id} · {label}", width="stretch", key=f"preset_{claim_id}",
                on_click=_select_claim, args=(claim_id,), kwargs={"external": True},
            )

        st.subheader("Recent audited runs")
        if cases:
            by_id = {case.case_id: case for case in cases}

            def audit_label(case_id: str) -> str:
                case = by_id[case_id]
                review = "Decision saved" if case.analyst_decision else "Awaiting decision"
                return f"{case.claim.claim_id} · {case.created_at} · {review}"

            case_id = st.selectbox(
                "Audited run", list(by_id), index=None, format_func=audit_label,
                placeholder="Choose an audited run",
            )
            if case_id:
                case = by_id[case_id]
                st.button(
                    "Open audited run", width="stretch", on_click=_select_claim,
                    args=(case.claim.claim_id, case), kwargs={"external": True},
                )
        else:
            st.caption("Completed triage runs will appear here.")
    return tier, limit


def _queue_workspace(queue: QueueResponse, health: HealthResponse) -> None:
    rate = queue.auto_approve_count / queue.total_matching if queue.total_matching else 0.0
    matching, bypassed, routed, avoided = st.columns(4)
    matching.metric("Matching claims", f"{queue.total_matching:,}", border=True)
    bypassed.metric("Auto-approve", f"{queue.auto_approve_count:,} · {rate:.1%}", border=True)
    routed.metric("Escalate", f"{queue.escalate_count:,}", border=True)
    avoided.metric("Est. LLM calls avoided", f"{queue.auto_approve_count:,}", border=True)
    st.caption("Estimates use default routing across all matching claims. Each bypass has $0.0000 in LLM cost.")

    st.subheader("Prioritized queue")
    if not queue.items:
        st.info("No claims match the current filters.")
        return

    table, overview = st.columns([3, 2])
    claim_ids = [item.claim_id for item in queue.items]
    revision = st.session_state.get("queue_revision", 0)
    key = f"queue_{revision}_{'_'.join(claim_ids)}"

    def select_row() -> None:
        rows = st.session_state[key]["selection"]["rows"]
        if rows:
            _select_claim(claim_ids[rows[0]])

    table.caption(
        f"Showing top {len(queue.items):,} highest-risk of {queue.total_matching:,} matching claims. "
        "Select a row to triage."
    )
    table.dataframe(
        [{
            "Claim": item.claim_id,
            "Risk": item.risk_tier.upper(),
            "Fraud probability": item.fraud_probability,
            "Anomaly score": item.anomaly_score,
            "Audited": item.already_triaged,
        } for item in queue.items],
        column_config={
            "Fraud probability": st.column_config.NumberColumn(format="percent"),
            "Anomaly score": st.column_config.NumberColumn(format="%.3f"),
        },
        hide_index=True, width="stretch", height=340, key=key,
        on_select=select_row, selection_mode="single-row",
    )
    overview.caption("Risk for visible claims · dashed lines mark escalation thresholds")
    overview.plotly_chart(build_risk_overview_chart(
        queue.items, escalation_prob_threshold=health.escalation_prob_threshold,
        anomaly_threshold=health.anomaly_threshold,
    ), width="stretch", config={"displaylogo": False})


def _stage_one(case: TriageCaseResponse) -> None:
    claim, score = case.claim, case.ml_score
    st.subheader("Stage 1 · ML risk")
    route = "ESCALATED" if score.escalate_to_llm else "AUTO-APPROVED"
    badge = st.warning if score.escalate_to_llm else st.success
    badge(f"{score.risk_tier.upper()} · {route}")
    fraud, anomaly, latency = st.columns(3)
    fraud.metric("Fraud probability", f"{score.fraud_probability:.2%}")
    anomaly.metric("Anomaly score", f"{score.anomaly_score:.3f}")
    latency.metric("Scoring", f"{score.scoring_ms:,.1f} ms")
    for reason in score.escalation_reasons:
        st.text(format_label(reason))

    st.markdown("**TreeSHAP drivers**")
    chart = build_shap_driver_chart(score.top_drivers)
    if chart is None:
        st.caption("No feature contributions were recorded.")
    else:
        st.plotly_chart(chart, width="stretch", config={"displaylogo": False})

    order, refund = st.columns(2)
    order.metric("Order value", format_inr(claim.order_value_inr))
    refund.metric("Refund requested", format_inr(claim.refund_requested_inr))
    st.text(f"Parcel weight · {claim.outbound_weight_g:,.1f} g outbound / {claim.returned_weight_g:,.1f} g returned")
    st.text(f"Payment · {format_label(claim.payment_method)}")
    if claim.is_vip:
        st.badge("VIP", color="blue")


def _stage_two(case: TriageCaseResponse) -> None:
    st.subheader("Stage 2 · Investigation")
    st.metric("Recommended action", format_label(case.final_recommended_action))
    telemetry, brief = case.telemetry, case.brief
    if brief is None:
        if not telemetry.llm_called and not telemetry.error_message and case.final_recommended_action == "approve_refund":
            st.success("Stage 2 LLM bypassed · $0.0000 cost")
        else:
            st.warning("Stage 2 produced no brief. This case needs analyst review.")
            if telemetry.error_message:
                st.text(telemetry.error_message)
    else:
        typology, confidence = st.columns(2)
        typology.metric("Suspected typology", format_label(brief.suspected_typology))
        confidence.metric("Confidence", format_label(brief.confidence))
        st.text(brief.executive_summary)
        st.markdown("**Evidence citations**")
        if not brief.evidence_citations:
            st.caption("No grounded citations remained after validation.")
        for citation in brief.evidence_citations:
            st.text(citation.source_id)
            st.text(citation.snippet)
        st.text_area(
            "Customer message draft", value=brief.customer_message_draft, height=125,
            key=f"draft_{case.case_id}", help="Edit or copy locally. Changes to this draft are not saved.",
        )

    st.markdown("**Guardrail audit**")
    report = case.guardrail
    if report is None:
        st.info("Guardrails did not run. There was no investigation brief.")
        return
    if report.passed:
        st.success("Deterministic guardrails passed cleanly.")
    else:
        st.warning("Deterministic guardrails fired.")
    st.text(f"{report.original_action} → {report.final_action}")
    st.text(f"Invalid citations removed · {', '.join(report.invalid_citations_removed) or 'None'}")
    st.text("Policy overrides")
    for override in report.policy_overrides or ["None"]:
        st.text(override)


def _inspect_case(case: TriageCaseResponse) -> None:
    evidence_tab, telemetry_tab = st.tabs(["Unstructured evidence", "Telemetry & cost comparison"])
    with evidence_tab:
        labels = {"TICKET": "Customer ticket", "QC": "Warehouse QC note", "COURIER": "Courier log"}
        for source_id, note in tagged_evidence(case.evidence).items():
            label = labels[source_id.split(":", 1)[0]]
            st.markdown(f"**{label}**")
            st.text(source_id)
            st.text(note)
    with telemetry_tab:
        data = case.telemetry
        cost, baseline = st.columns(2)
        cost.metric("Estimated cost for this run", format_cost(data.estimated_cost_usd))
        baseline.metric("Bypass cost", format_cost(0))
        st.dataframe(
            [{"Metric": name, "Value": value} for name, value in (
                ("llm_called", "Yes" if data.llm_called else "No"),
                ("model_name", data.model_name or "—"),
                ("llm_ms", f"{data.llm_ms:,.1f}"),
                ("prompt_tokens", f"{data.prompt_tokens:,}"),
                ("output_tokens", f"{data.output_tokens:,}"),
                ("estimated_cost_usd", format_cost(data.estimated_cost_usd)),
                ("attempts", str(data.attempts)),
            )],
            hide_index=True, width="stretch",
        )


def _decision_form(client: httpx.Client, case: TriageCaseResponse, path: str) -> None:
    st.subheader("Analyst decision")
    saved = case.analyst_decision
    if saved:
        st.success(f"Saved {format_label(saved.decision)} · {saved.decided_at}")
    with st.form(f"decision_{case.case_id}"):
        decision = st.selectbox(
            "Final decision", ACTIONS, format_func=format_label,
            index=ACTIONS.index(saved.decision if saved else case.final_recommended_action),
        )
        note = st.text_area("Analyst note", value=saved.analyst_note if saved else "")
        submitted = st.form_submit_button("Save Analyst Decision", type="primary", width="stretch")
    if submitted:
        st.session_state.active_case = _post(client, f"/cases/{path}/decision", {
            "decision": decision, "analyst_note": note, "case_id": case.case_id,
        }, TriageCaseResponse)
        st.rerun()


def _workspace(client: httpx.Client) -> None:
    health = HealthResponse.model_validate_json(_get_json(client, "/health"))
    unavailable = [
        label for label, ready in (
            ("warehouse", health.warehouse_ready), ("scoring artifacts", health.artifacts_ready),
            ("case store", health.case_store_ready),
        ) if not ready
    ]
    if unavailable:
        st.error(f"Backend resources unavailable · {', '.join(unavailable)}")
        st.code(r".\.venv\Scripts\python.exe scripts\train_and_score.py", language="powershell")
        st.caption("Restart FastAPI after preparing the warehouse and model artifacts.")
        st.code(START_BACKEND, language="powershell")
        return

    cases = RECENT_CASES.validate_json(_get_json(client, "/cases", limit=20))
    tier, limit = _sidebar(health, cases)
    params = {"risk_tier": tier} if tier != "All" else {}
    queue = QueueResponse.model_validate_json(
        _get_json(client, "/queue", limit=limit, prioritize=True, **params),
    )
    _queue_workspace(queue, health)
    st.divider()

    selected = st.session_state.get("selected_claim")
    st.subheader(f"Claim {selected}" if selected else "Claim triage")
    if not selected:
        st.caption("Select a queue row, demo claim, or audited run to get started.")
        return
    case = st.session_state.get("active_case")
    if case is not None:
        st.caption(f"Audit run · {case.created_at}")
    action, options = st.columns([1, 3], vertical_alignment="center")
    path = quote(selected, safe="")
    force = options.checkbox("Force Stage 2 LLM Review", key="force_review")
    if action.button("Run Triage", type="primary", width="stretch"):
        try:
            with st.spinner(f"Running triage for {selected}…"):
                st.session_state.active_case = _post(
                    client, f"/triage/{path}", {"force_llm": force}, TriageCaseResponse,
                )
        except (httpx.HTTPError, ValidationError) as error:
            _show_error(error)
        else:
            st.rerun()
    if case is None:
        return

    ml, investigation = st.columns([1, 1], gap="medium")
    with ml.container(border=True):
        _stage_one(case)
    with investigation.container(border=True):
        _stage_two(case)
    _inspect_case(case)
    _decision_form(client, case, path)


def main() -> None:
    st.set_page_config(page_title="Return Lens · Analyst Triage Queue", layout="wide")
    st.title("Analyst Triage Queue")
    api_url = os.getenv("RETURN_LENS_API_URL", API_URL)
    _ensure_embedded_backend(api_url)
    with httpx.Client(base_url=api_url, timeout=30.0) as client:
        try:
            _workspace(client)
        except (httpx.HTTPError, ValidationError) as error:
            _show_error(error)


if __name__ == "__main__":
    main()
