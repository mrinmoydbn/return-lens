"""Run Stage 1, gate Stage 2, and persist each completed triage."""

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .dataset import read_claim_context
from .guardrail import validate_brief_with_guardrail
from .investigator import ClaimInvestigator
from .schemas import Action, LLMTelemetry, TriageCaseResponse
from .scorer import TriageScorer
from .storage import CaseStore


class ReturnTriagePipeline:
    def __init__(
        self, db_path: Path, scorer: TriageScorer,
        investigator: ClaimInvestigator, case_store: CaseStore,
    ) -> None:
        self.db_path = Path(db_path)
        self.scorer = scorer
        self.investigator = investigator
        self.case_store = case_store

    def triage_claim(self, claim_id: str, force_llm: bool = False) -> TriageCaseResponse:
        score = self.scorer.score_claim(self.db_path, claim_id)
        investigate = score.escalate_to_llm or force_llm
        claim, evidence, policies = read_claim_context(
            self.db_path, claim_id, include_policies=investigate,
        )
        brief = guardrail = None
        telemetry = LLMTelemetry()
        action: Action = "approve_refund"
        if investigate:
            action = "hold_for_fraud_review"
            brief, telemetry = self.investigator.investigate(claim, score, evidence, policies)
            if brief is not None:
                brief, guardrail = validate_brief_with_guardrail(brief, claim, score, evidence, policies)
                action = brief.recommended_action
        case = TriageCaseResponse(
            case_id=str(uuid4()), claim=claim, evidence=evidence, ml_score=score, brief=brief,
            guardrail=guardrail, final_recommended_action=action, telemetry=telemetry,
            created_at=datetime.now(UTC).isoformat(),
        )
        self.case_store.save_case(case)
        return case
