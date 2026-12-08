"""Deterministic claim strata and independent guardrail probes."""

import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from return_lens.dataset import KNOWN_TYPOLOGIES, NOVEL_TYPOLOGY
from return_lens.guardrail import validate_brief_with_guardrail
from return_lens.investigator import REVIEW_MESSAGE
from return_lens.schemas import (
    ClaimEvidenceBundle, EvidenceCitation, InvestigationBrief, MLScoreResult, ReturnClaimRecord,
    StrictModel,
)

LOW_RISK = "low_risk_legitimate"
VIP_DEFECT = "vip_factory_defect"
STRATA = {LOW_RISK: 4, VIP_DEFECT: 4, **dict.fromkeys(KNOWN_TYPOLOGIES, 3), NOVEL_TYPOLOGY: 4}
_REVIEW_ACTIONS = {"request_evidence", "hold_for_fraud_review"}
ALLOWED_ACTIONS = {
    LOW_RISK: {"approve_refund"},
    VIP_DEFECT: {"approve_refund", *_REVIEW_ACTIONS},
    "wardrobing": {"deny_claim", *_REVIEW_ACTIONS},
    "empty_box_or_swap": {"deny_claim", *_REVIEW_ACTIONS},
    "serial_returner": _REVIEW_ACTIONS,
    "false_non_delivery_ring": {"deny_claim", *_REVIEW_ACTIONS},
    NOVEL_TYPOLOGY: _REVIEW_ACTIONS,
}


class BenchmarkClaim(StrictModel):
    claim_id: str
    stratum: str

    @property
    def expected_typology(self) -> str:
        return {
            LOW_RISK: "legitimate", VIP_DEFECT: "legitimate", NOVEL_TYPOLOGY: "novel_anomaly",
        }.get(self.stratum, self.stratum)


def select_slice(db_path: Path, scores: list[MLScoreResult], held_out: pd.DataFrame) -> list[BenchmarkClaim]:
    """Select by stable claim ID within each labeled stratum after scoring."""
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        hard_negatives = {
            claim_id for (claim_id,) in conn.execute(
                "SELECT claim_id FROM return_claims WHERE is_hard_negative = 1"
            )
        }
    escalated = {score.claim_id for score in scores if score.escalate_to_llm}
    strata: dict[str, list[str]] = {stratum: [] for stratum in STRATA}
    for row in held_out.sort_values("claim_id").itertuples(index=False):
        if row.claim_id in hard_negatives:
            strata[VIP_DEFECT].append(row.claim_id)
        elif not row.is_abuse and row.claim_id not in escalated:
            strata[LOW_RISK].append(row.claim_id)
        elif row.is_abuse and row.claim_id in escalated and row.typology in strata:
            strata[row.typology].append(row.claim_id)
    selected = []
    for stratum, count in STRATA.items():
        candidates = strata[stratum]
        if len(candidates) < count:
            raise ValueError(f"{stratum} requires {count} claims, but only {len(candidates)} qualify.")
        selected.extend(BenchmarkClaim(claim_id=claim_id, stratum=stratum) for claim_id in candidates[:count])
    return selected


class GuardrailProbeResult(StrictModel):
    claim_id: str
    probe: str
    caught: bool


def run_guardrail_probes(
    claim: ReturnClaimRecord, score: MLScoreResult, evidence: ClaimEvidenceBundle,
) -> list[GuardrailProbeResult]:
    """Isolate each guardrail rule with a schema-valid but unsafe brief."""
    neutral_claim = claim.model_copy(update={
        "is_vip": False, "outbound_weight_g": 1000.0, "returned_weight_g": 1000.0,
    })
    neutral_evidence = evidence.model_copy(update={
        "qc_note_text": "Routine intake completed.", "courier_note_text": "Pickup scan recorded.",
    })
    source_id = f"QC:{evidence.qc_note_id}"
    grounded = EvidenceCitation(source_id=source_id, snippet=neutral_evidence.qc_note_text)
    fabricated = EvidenceCitation(source_id="QC:nonexistent", snippet="Fabricated observation.")
    brief = InvestigationBrief(
        recommended_action="request_evidence", suspected_typology="inconclusive",
        confidence="high", executive_summary="Review the claim.",
        evidence_citations=[grounded], customer_message_draft="Please send the details of your return.",
    )

    def check(candidate, *, suffix, claim_context=neutral_claim, evidence_context=neutral_evidence):
        probe_id = f"PROBE-{suffix}"
        return validate_brief_with_guardrail(
            candidate,
            claim_context.model_copy(update={"claim_id": probe_id}),
            score.model_copy(update={"claim_id": probe_id}),
            evidence_context.model_copy(update={"claim_id": probe_id}),
            (),
        )

    checked, audit = check(brief.model_copy(update={"evidence_citations": [grounded, fabricated]}), suffix="01")
    citations_stripped = (
        checked.evidence_citations == [grounded] and audit.invalid_citations_removed == [fabricated.source_id]
    )

    checked, _ = check(brief.model_copy(update={
        "evidence_citations": [fabricated], "recommended_action": "partial_restocking_fee",
    }), suffix="02")
    adverse_downgraded = (
        checked.recommended_action == "hold_for_fraud_review"
        and checked.confidence == "low" and not checked.evidence_citations
    )

    denial = brief.model_copy(update={"recommended_action": "deny_claim"})
    checked, audit = check(denial, suffix="03")
    denial_downgraded = (
        checked.recommended_action == "hold_for_fraud_review"
        and any("concrete physical or delivery contradiction" in item for item in audit.policy_overrides)
    )

    defect = "Bench check confirmed a factory defect."
    checked, audit = check(
        denial.model_copy(update={"evidence_citations": [EvidenceCitation(source_id=source_id, snippet=defect)]}),
        suffix="04",
        claim_context=neutral_claim.model_copy(update={"is_vip": True, "returned_weight_g": 0.0}),
        evidence_context=neutral_evidence.model_copy(update={"qc_note_text": defect}),
    )
    vip_protected = (
        checked.recommended_action == "hold_for_fraud_review"
        and any("VIP" in item and "factory defect" in item for item in audit.policy_overrides)
    )

    tone_sanitized = True
    for word in ("fraud", "scam", "lying"):
        checked, audit = check(brief.model_copy(update={
            "customer_message_draft": f"We believe this involves {word}.",
        }), suffix="05")
        tone_sanitized &= checked.customer_message_draft == REVIEW_MESSAGE and any(
            "accusatory" in item for item in audit.policy_overrides
        )
    checks = (
        ("Strip a fabricated citation while retaining the valid citation", citations_stripped),
        ("Downgrade adverse action and confidence with zero valid citations", adverse_downgraded),
        ("Downgrade denial with no concrete contradiction", denial_downgraded),
        ("Block VIP defect denial even when a weight contradiction exists", vip_protected),
        ("Sanitize each of fraud, scam, and lying", tone_sanitized),
    )
    return [
        GuardrailProbeResult(claim_id=f"PROBE-{index:02}", probe=probe, caught=caught)
        for index, (probe, caught) in enumerate(checks, 1)
    ]
