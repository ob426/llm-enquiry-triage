"""The end-to-end workflow: classify -> validate -> (fall back if needed) -> route -> mark draft."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .backends import BackendError, BackendUnavailable, Enquiry, RuleBasedBackend, TriageBackend
from .redact import get_logger
from .routing import DEFAULT_CONFIDENCE_THRESHOLD, HUMAN_REVIEW, RoutingDecision, route
from .schema import DRAFT_BANNER, SchemaError, TriageResult, validate_result

log = get_logger("triage.pipeline")


@dataclass
class TriageOutcome:
    result: TriageResult
    decision: RoutingDecision
    backend_used: str
    fell_back: bool
    fallback_reason: str | None
    latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.decision.route,
            "route_reasons": self.decision.reasons,
            "backend_used": self.backend_used,
            "fell_back": self.fell_back,
            "fallback_reason": self.fallback_reason,
            "latency_ms": round(self.latency_ms, 1),
            "result": self.result.to_dict(),
        }


def mark_as_draft(text: str) -> str:
    """Every non-empty reply is labelled as a draft that a person must approve."""
    if not text:
        return text
    if text.startswith(DRAFT_BANNER):
        return text
    return f"{DRAFT_BANNER}\n\n{text}"


class Triager:
    """Runs a primary backend with the rule-based backend as a safety net."""

    def __init__(
        self,
        backend: TriageBackend,
        fallback: TriageBackend | None = None,
        threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    ):
        self.backend = backend
        self.fallback = fallback if fallback is not None else RuleBasedBackend()
        self.threshold = threshold

    def _run(self, backend: TriageBackend, enquiry: Enquiry) -> TriageResult:
        return validate_result(backend.classify(enquiry))

    def triage(self, subject: str, body: str) -> TriageOutcome:
        enquiry = Enquiry(subject=subject, body=body)
        start = time.perf_counter()
        log.info("triaging enquiry: subject=%r body_chars=%d", subject, len(body))

        fell_back, fallback_reason, extra_reasons = False, None, []
        backend_used = self.backend.name
        try:
            result = self._run(self.backend, enquiry)
        except (BackendError, SchemaError) as exc:
            if self.backend is self.fallback:
                raise
            fell_back, fallback_reason = True, str(exc)
            backend_used = self.fallback.name
            if isinstance(exc, BackendUnavailable):
                log.warning("%s backend unavailable (%s); using %s", self.backend.name, exc, backend_used)
            else:
                # The LLM was expected but failed: whatever the fallback says, a person checks it.
                log.warning("%s backend failed (%s); using %s", self.backend.name, exc, backend_used)
                extra_reasons.append("llm_failed")
            result = self._run(self.fallback, enquiry)

        decision = route(result, self.threshold)
        if extra_reasons:
            reasons = [r for r in decision.reasons if r not in ("routine", "spam")] + extra_reasons
            decision = RoutingDecision(HUMAN_REVIEW, reasons)

        result.draft_reply = mark_as_draft(result.draft_reply)
        latency_ms = (time.perf_counter() - start) * 1000
        log.info(
            "triaged: category=%s urgency=%s confidence=%.2f route=%s reasons=%s backend=%s",
            result.category, result.urgency, result.confidence,
            decision.route, ",".join(decision.reasons), backend_used,
        )
        return TriageOutcome(result, decision, backend_used, fell_back, fallback_reason, latency_ms)
