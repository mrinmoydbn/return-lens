"""Typed boundaries for return claims, evidence, and model results."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class ReturnClaimRecord(StrictModel):
    claim_id: str
    order_id: str
    customer_id: str
    product_id: str
    category: str
    claim_timestamp: datetime
    order_timestamp: datetime
    delivery_timestamp: datetime
    order_value_inr: float = Field(ge=0)
    refund_requested_inr: float = Field(ge=0)
    outbound_weight_g: float = Field(gt=0)
    returned_weight_g: float = Field(ge=0)
    return_reason: str
    device_id: str
    shipping_address_hash: str
    payment_method: str
    is_vip: bool


class ClaimEvidenceBundle(StrictModel):
    claim_id: str
    customer_ticket_id: str
    customer_ticket_text: str
    qc_note_id: str
    qc_note_text: str
    courier_event_id: str
    courier_note_text: str


class FeatureContribution(StrictModel):
    feature: str
    value: float
    contribution: float
    direction: Literal["increases_risk", "decreases_risk"]


class MLScoreResult(StrictModel):
    claim_id: str
    fraud_probability: float = Field(ge=0, le=1)
    anomaly_score: float = Field(ge=0, le=1)
    risk_tier: Literal["low", "medium", "high"]
    escalate_to_llm: bool
    escalation_reasons: list[str]
    top_drivers: list[FeatureContribution]
    scoring_ms: float = Field(ge=0)


class ModelEvaluationReport(StrictModel):
    train_rows: int = Field(ge=0)
    val_rows: int = Field(ge=0)
    test_rows: int = Field(ge=0)
    pr_auc: float = Field(ge=0, le=1)
    roc_auc: float = Field(ge=0, le=1)
    brier_score: float = Field(ge=0, le=1)
    precision_at_top_10pct: float = Field(ge=0, le=1)
    recall_at_threshold: float = Field(ge=0, le=1)
    auto_approve_rate: float = Field(ge=0, le=1)
    novel_anomaly_recall_supervised_only: float = Field(ge=0, le=1)
    novel_anomaly_recall_hybrid: float = Field(ge=0, le=1)
