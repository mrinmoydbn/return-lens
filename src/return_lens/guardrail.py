"""Apply deterministic citation, adverse-action, and customer tone checks."""

import re
import unicodedata
from collections.abc import Sequence

from .investigator import REVIEW_MESSAGE, investigation_sources
from .schemas import (
    ClaimEvidenceBundle, GuardrailReport, InvestigationBrief, MLScoreResult, PolicyRule,
    ReturnClaimRecord,
)

_ADVERSE = {"deny_claim", "partial_restocking_fee"}
_ACCUSATORY = re.compile(
    r"\b(?:fraud\w*|scam\w*|lying|liar\w*|lied|cheat\w*|dishonest\w*)\b"
)
_DEFECT_CONFIRMATION = re.compile(
    r"(?:(?:bench check |qc |inspection )?(?:confirmed|verified|found) (?:an? |the )?"
    r"(?:factory|manufacturing) defect|(?:factory|manufacturing) defect (?:was )?(?:confirmed|verified)"
    r"|qc-confirmed (?:factory|manufacturing) defect)"
)
_QC_CONTRADICTIONS = {
    "unit serial mismatched and carton seal appeared tampered", "unit serial mismatched",
    "carton seal appeared tampered", "carton seal was tampered with", "tampering confirmed",
    "worn odor and creases observed", "item was worn", "item was swapped",
    "the item was worn", "the item was swapped", "serial number mismatch confirmed",
}
_DELIVERY_CONFIRMATIONS = {
    "gps matched the drop location and the delivery otp was verified at handoff",
    "gps and otp confirmed delivery",
}


def _statements(note: str) -> set[str]:
    return {" ".join(sentence.casefold().split()) for sentence in re.split(r"[.!?]+", note)}


def validate_brief_with_guardrail(
    brief: InvestigationBrief, claim: ReturnClaimRecord, score: MLScoreResult,
    evidence: ClaimEvidenceBundle, policies: Sequence[PolicyRule],
) -> tuple[InvestigationBrief, GuardrailReport]:
    """Ground IDs against the prompt and assess denial using warehouse evidence."""
    allowed = investigation_sources(score, evidence, policies)
    valid = [citation for citation in brief.evidence_citations if citation.source_id in allowed]
    invalid = [citation.source_id for citation in brief.evidence_citations if citation.source_id not in allowed]
    overrides = []
    action = original = brief.recommended_action
    confidence = brief.confidence
    draft = brief.customer_message_draft
    if not valid:
        confidence = "low"
        if action in _ADVERSE:
            action = "hold_for_fraud_review"
        overrides.append("No valid citations remain. Use low confidence and route adverse actions to review.")
    if original == "deny_claim":
        qc = _statements(evidence.qc_note_text)
        courier = _statements(evidence.courier_note_text)
        weight_gap = abs(claim.outbound_weight_g - claim.returned_weight_g) / claim.outbound_weight_g
        contradiction = (
            weight_gap >= 0.20
            or bool(qc & _QC_CONTRADICTIONS)
            or (
                claim.return_reason == "item_never_arrived"
                and bool(courier & _DELIVERY_CONFIRMATIONS)
            )
        )
        if claim.is_vip and any(_DEFECT_CONFIRMATION.fullmatch(statement) for statement in qc):
            action = "hold_for_fraud_review"
            overrides.append("Denial blocked for a VIP with a QC-confirmed factory defect.")
        if not contradiction:
            action = "hold_for_fraud_review"
            overrides.append("Denial requires a concrete physical or delivery contradiction.")
    if _ACCUSATORY.search(unicodedata.normalize("NFKC", draft).casefold()):
        draft = REVIEW_MESSAGE
        overrides.append("Replaced accusatory customer language with a neutral review message.")
    if action != original:
        draft = REVIEW_MESSAGE
    checked = brief.model_copy(update={
        "recommended_action": action, "confidence": confidence,
        "evidence_citations": valid, "customer_message_draft": draft,
    })
    return checked, GuardrailReport(
        passed=not invalid and not overrides, invalid_citations_removed=invalid,
        policy_overrides=overrides, original_action=original, final_action=action,
    )
