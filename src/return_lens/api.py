"""Local FastAPI backend for the held-out queue and triage audit history."""

import os
import sqlite3
from contextlib import asynccontextmanager, closing
from datetime import UTC, datetime
from pathlib import Path
from pickle import UnpicklingError
from typing import Annotated

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from pydantic import Field

from .dataset import open_warehouse
from .features import build_feature_frame
from .investigator import GeminiClaimInvestigator, MockClaimInvestigator
from .pipeline import ReturnTriagePipeline
from .schemas import Action, RiskTier, StrictModel, TriageCaseResponse
from .scorer import TEST_START, load_scorer
from .storage import CaseStore

ROOT = Path(__file__).resolve().parents[2]
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]


class HealthResponse(StrictModel):
    warehouse_ready: bool
    artifacts_ready: bool
    case_store_ready: bool
    model_name: str
    escalation_prob_threshold: float | None
    anomaly_threshold: float | None


class QueueItem(StrictModel):
    claim_id: str
    claim_timestamp: datetime
    fraud_probability: float
    anomaly_score: float
    risk_tier: RiskTier
    escalate_to_llm: bool
    already_triaged: bool


class QueueResponse(StrictModel):
    items: list[QueueItem]
    total: int
    total_matching: int = Field(ge=0)
    auto_approve_count: int = Field(ge=0)
    escalate_count: int = Field(ge=0)
    limit: int
    offset: int


class TriageRequest(StrictModel):
    force_llm: bool = False


class DecisionRequest(StrictModel):
    decision: Action
    analyst_note: str
    case_id: str | None = None


def get_pipeline(request: Request) -> ReturnTriagePipeline:
    pipeline = request.app.state.pipeline
    if pipeline is None:
        raise HTTPException(503, "Triage resources are unavailable.")
    return pipeline


def get_case_store(request: Request) -> CaseStore:
    store = request.app.state.case_store
    if store is None:
        raise HTTPException(503, "Case store is unavailable.")
    return store


Pipeline = Annotated[ReturnTriagePipeline, Depends(get_pipeline)]
Store = Annotated[CaseStore, Depends(get_case_store)]


def create_app(pipeline: ReturnTriagePipeline | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned_investigator = None
        if pipeline is not None:
            db_path, scorer = pipeline.db_path, pipeline.scorer
            store, investigator = pipeline.case_store, pipeline.investigator
        else:
            load_dotenv(ROOT / ".env")
            db_path = ROOT / os.getenv("DATABASE_PATH", "data/returns.db")
            try:
                scorer = load_scorer(ROOT / os.getenv("MODEL_DIR", "artifacts"))
            except (OSError, ValueError, TypeError, EOFError, ImportError, UnpicklingError):
                scorer = None
            try:
                store = CaseStore(ROOT / os.getenv("CASE_STORE_PATH", "storage/cases.db"))
            except (OSError, sqlite3.Error):
                store = None
            mode = os.getenv("INVESTIGATOR_MODE", "gemini").lower()
            if mode == "mock":
                investigator = MockClaimInvestigator()
            elif mode == "gemini":
                investigator = owned_investigator = GeminiClaimInvestigator()
            else:
                raise ValueError("INVESTIGATOR_MODE must be gemini or mock.")
        try:
            with closing(open_warehouse(db_path)) as conn:
                tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
                warehouse_ready = {
                    "customers", "orders", "return_claims", "claim_evidence", "policy_rules",
                } <= tables
        except sqlite3.Error:
            warehouse_ready = False
        app.state.health = HealthResponse(
            warehouse_ready=warehouse_ready, artifacts_ready=scorer is not None,
            case_store_ready=store is not None, model_name=investigator.model_name,
            escalation_prob_threshold=scorer.escalation_prob_threshold if scorer else None,
            anomaly_threshold=scorer.anomaly_threshold if scorer else None,
        )
        app.state.case_store = store
        app.state.pipeline = None
        if warehouse_ready and scorer is not None and store is not None:
            app.state.pipeline = pipeline or ReturnTriagePipeline(db_path, scorer, investigator, store)
        try:
            yield
        finally:
            if owned_investigator is not None:
                owned_investigator.close()

    app = FastAPI(title="Return Lens", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request, response: Response) -> HealthResponse:
        status = request.app.state.health
        if not (status.warehouse_ready and status.artifacts_ready and status.case_store_ready):
            response.status_code = 503
        return status

    @app.get("/queue")
    def queue(
        triage: Pipeline, risk_tier: RiskTier | None = None, limit: Limit = 50, offset: Offset = 0,
        prioritize: bool = False,
    ) -> QueueResponse:
        frame = build_feature_frame(triage.db_path)
        recent = frame.loc[frame["claim_timestamp"] >= TEST_START].iloc[::-1]
        if recent.empty:
            return QueueResponse(
                items=[], total=0, total_matching=0, auto_approve_count=0, escalate_count=0,
                limit=limit, offset=offset,
            )
        scored = recent[["claim_id", "claim_timestamp"]].join(triage.scorer.predict_scores(recent))
        triaged_ids = triage.case_store.triaged_claim_ids()
        items = []
        for row in scored.itertuples(index=False):
            tier = triage.scorer.risk_tier(row.fraud_probability, row.anomaly_score)
            if risk_tier is None or tier == risk_tier:
                items.append(QueueItem(
                    claim_id=row.claim_id, claim_timestamp=row.claim_timestamp.to_pydatetime().replace(tzinfo=UTC),
                    fraud_probability=row.fraud_probability, anomaly_score=row.anomaly_score,
                    risk_tier=tier, escalate_to_llm=row.escalate_to_llm,
                    already_triaged=row.claim_id in triaged_ids,
                ))
        if prioritize:
            priority = {"high": 0, "medium": 1, "low": 2}
            items.sort(key=lambda item: (
                priority[item.risk_tier], -item.fraud_probability, -item.anomaly_score,
            ))
        total_matching = len(items)
        escalate_count = sum(item.escalate_to_llm for item in items)
        return QueueResponse(
            items=items[offset:offset + limit], total=total_matching, total_matching=total_matching,
            auto_approve_count=total_matching - escalate_count, escalate_count=escalate_count,
            limit=limit, offset=offset,
        )

    @app.post("/triage/{claim_id}")
    def triage_claim(
        claim_id: str, triage: Pipeline, body: TriageRequest | None = None,
    ) -> TriageCaseResponse:
        try:
            return triage.triage_claim(claim_id, force_llm=body.force_llm if body else False)
        except KeyError:
            raise HTTPException(404, "Claim not found.") from None

    @app.get("/cases")
    def list_cases(store: Store, limit: Limit = 50, offset: Offset = 0) -> list[TriageCaseResponse]:
        return store.list_recent_cases(limit, offset)

    @app.get("/cases/{claim_id}")
    def get_case(claim_id: str, store: Store) -> TriageCaseResponse:
        case = store.get_by_claim_id(claim_id)
        if case is None:
            raise HTTPException(404, "Case not found.")
        return case

    @app.post("/cases/{claim_id}/decision")
    def record_decision(claim_id: str, body: DecisionRequest, store: Store) -> TriageCaseResponse:
        case = store.record_analyst_decision(claim_id, body.decision, body.analyst_note, case_id=body.case_id)
        if case is None:
            raise HTTPException(404, "Case not found.")
        return case

    return app


app = create_app()
