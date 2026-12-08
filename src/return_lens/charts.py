"""Plotly figures for the analyst queue and saved triage results."""

from collections.abc import Sequence

import plotly.graph_objects as go

from .api import QueueItem
from .schemas import FeatureContribution
from .scorer import DEFAULT_ANOMALY_THRESHOLD, DEFAULT_PROB_THRESHOLD

TEAL = "#0f766e"
CORAL = "#d75b51"


def build_shap_driver_chart(top_drivers: Sequence[FeatureContribution]) -> go.Figure | None:
    """Show the five largest absolute contributions to the raw model margin."""
    drivers = sorted(top_drivers, key=lambda driver: abs(driver.contribution), reverse=True)[:5]
    if not drivers:
        return None

    figure = go.Figure(go.Bar(
        y=[driver.feature for driver in drivers],
        x=[driver.contribution for driver in drivers],
        orientation="h",
        marker_color=[CORAL if driver.direction == "increases_risk" else TEAL for driver in drivers],
        customdata=[[repr(driver.value), repr(driver.contribution)] for driver in drivers],
        hovertemplate=(
            "<b>%{y}</b><br>Raw value: %{customdata[0]}<br>"
            "Contribution: %{customdata[1]}<extra></extra>"
        ),
    ))
    figure.update_layout(
        height=285, margin=dict(l=0, r=16, t=10, b=0),
        xaxis=dict(title="TreeSHAP contribution to raw model margin", zeroline=True),
        yaxis=dict(autorange="reversed", automargin=True),
    )
    return figure


def build_risk_overview_chart(
    queue_items: Sequence[QueueItem], *,
    escalation_prob_threshold: float = DEFAULT_PROB_THRESHOLD,
    anomaly_threshold: float = DEFAULT_ANOMALY_THRESHOLD,
) -> go.Figure:
    """Plot both escalation gates using the queue and the serving thresholds."""
    figure = go.Figure()
    for escalated, label, color, symbol in (
        (False, "Auto-approve", TEAL, "circle"),
        (True, "Escalate", CORAL, "diamond"),
    ):
        group = [item for item in queue_items if item.escalate_to_llm == escalated]
        figure.add_scatter(
            name=label, mode="markers", text=[item.claim_id for item in group],
            x=[item.fraud_probability for item in group],
            y=[item.anomaly_score for item in group],
            marker=dict(color=color, symbol=symbol, size=9, opacity=0.82),
            hovertemplate="<b>%{text}</b><br>Fraud probability: %{x:.2%}<br>Anomaly score: %{y:.3f}",
        )
    figure.add_vline(x=escalation_prob_threshold, line_dash="dash", line_color="#64748b")
    figure.add_hline(y=anomaly_threshold, line_dash="dash", line_color="#64748b")
    figure.update_layout(
        height=340, margin=dict(l=0, r=12, t=8, b=0),
        xaxis=dict(title="Fraud probability", range=[-0.025, 1.025], tickformat=".0%"),
        yaxis=dict(title="Anomaly score", range=[-0.025, 1.025]),
        legend=dict(orientation="h", yanchor="top", y=-0.23),
    )
    return figure
