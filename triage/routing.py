"""Confidence-based routing.

Nothing is ever sent automatically. The route decides which queue an enquiry lands in:

* ``approve_draft``   - routine enquiry; a person reviews the draft and clicks send.
* ``human_review``    - a person must read the enquiry and write the reply themselves.
                         Low-confidence, high-urgency and complaint items always go here.
* ``spam_quarantine`` - confidently spam; no reply is drafted, but the item stays
                         visible so a person can rescue a false positive.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .schema import TriageResult

APPROVE_DRAFT = "approve_draft"
HUMAN_REVIEW = "human_review"
SPAM_QUARANTINE = "spam_quarantine"
ROUTES = (APPROVE_DRAFT, HUMAN_REVIEW, SPAM_QUARANTINE)

DEFAULT_CONFIDENCE_THRESHOLD = 0.6


@dataclass
class RoutingDecision:
    route: str
    reasons: list[str] = field(default_factory=list)

    @property
    def needs_human(self) -> bool:
        return self.route == HUMAN_REVIEW


def route(result: TriageResult, threshold: float = DEFAULT_CONFIDENCE_THRESHOLD) -> RoutingDecision:
    reasons: list[str] = []
    if result.confidence < threshold:
        reasons.append("low_confidence")
    if result.urgency == "high":
        reasons.append("high_urgency")
    if result.is_complaint:
        reasons.append("complaint")

    if reasons:
        return RoutingDecision(HUMAN_REVIEW, reasons)
    if result.category == "spam":
        return RoutingDecision(SPAM_QUARANTINE, ["spam"])
    return RoutingDecision(APPROVE_DRAFT, ["routine"])
