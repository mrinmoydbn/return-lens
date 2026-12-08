import pytest

from return_lens.guardrail import validate_brief_with_guardrail
from return_lens.investigator import REVIEW_MESSAGE
from return_lens.schemas import EvidenceCitation, InvestigationBrief


def _denial(*ids):
    return InvestigationBrief(
        recommended_action="deny_claim", suspected_typology="inconclusive", confidence="high",
        executive_summary="Review the delivery record.",
        evidence_citations=[EvidenceCitation(source_id=id_, snippet="Recorded detail.") for id_ in ids],
        customer_message_draft="Thank you for contacting us about your return.",
    )


def test_strips_hallucinated_citations_and_replaces_accusatory_draft(ring_context):
    claim, score, evidence, policies = ring_context
    valid_id = f"COURIER:{evidence.courier_event_id}"
    brief = _denial("COURIER:made-up", valid_id)
    brief.customer_message_draft = "Our team believes you were LYING about this return."
    checked, report = validate_brief_with_guardrail(brief, claim, score, evidence, policies)
    assert not report.passed
    assert report.invalid_citations_removed == ["COURIER:made-up"]
    assert [c.source_id for c in checked.evidence_citations] == [valid_id]
    assert checked.customer_message_draft == REVIEW_MESSAGE
    assert any("accusatory" in rule for rule in report.policy_overrides)
    assert checked.recommended_action == "deny_claim"
    assert len(brief.evidence_citations) == 2


@pytest.mark.parametrize("action", ["deny_claim", "partial_restocking_fee", "approve_refund"])
def test_no_grounded_citations(ring_context, action):
    brief = _denial("SHAP:not_a_top_driver")
    brief.recommended_action = action
    checked, report = validate_brief_with_guardrail(brief, *ring_context)
    assert not checked.evidence_citations
    assert checked.confidence == "low"
    expected = "approve_refund" if action == "approve_refund" else "hold_for_fraud_review"
    assert report.final_action == checked.recommended_action == expected


def test_vip_defect_blocks_denial_even_with_physical_contradiction(ring_context):
    claim, score, evidence, policies = ring_context
    claim = claim.model_copy(update={"is_vip": True, "returned_weight_g": 0.0})
    evidence = evidence.model_copy(update={"qc_note_text": "Bench check confirmed a factory defect."})
    brief = _denial(f"QC:{evidence.qc_note_id}")
    checked, report = validate_brief_with_guardrail(brief, claim, score, evidence, policies)
    assert report.original_action == "deny_claim"
    assert checked.recommended_action == "hold_for_fraud_review"
    assert any("VIP" in rule and "factory defect" in rule for rule in report.policy_overrides)


@pytest.mark.parametrize(("returned_g", "expected"), [(799.0, "deny_claim"), (800.0, "deny_claim"),
                                                        (801.0, "hold_for_fraud_review")])
def test_denial_requires_affirmative_evidence_or_weight_gap(ring_context, returned_g, expected):
    claim, score, evidence, policies = ring_context
    claim = claim.model_copy(update={"outbound_weight_g": 1000.0, "returned_weight_g": returned_g})
    evidence = evidence.model_copy(update={
        "courier_note_text": "GPS did not match the drop location. The delivery OTP was not verified.",
        "qc_note_text": "No evidence the item was swapped. Item was not worn.",
    })
    brief = _denial(f"QC:{evidence.qc_note_id}", "POLICY:POL-04")
    checked, report = validate_brief_with_guardrail(brief, claim, score, evidence, policies)
    assert checked.recommended_action == expected
    assert report.passed == (expected == "deny_claim")
