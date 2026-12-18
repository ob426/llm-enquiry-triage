import pytest
from conftest import valid_payload

from triage.pipeline import Triager, mark_as_draft
from triage.routing import APPROVE_DRAFT, HUMAN_REVIEW, SPAM_QUARANTINE, route
from triage.schema import DRAFT_BANNER, validate_result
from triage.backends import RuleBasedBackend


def result(**overrides):
    return validate_result(valid_payload(**overrides))


def test_routine_confident_item_goes_to_draft_approval():
    decision = route(result(urgency="low", confidence=0.9))
    assert decision.route == APPROVE_DRAFT
    assert not decision.needs_human


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"confidence": 0.59}, "low_confidence"),
        ({"urgency": "high"}, "high_urgency"),
        ({"is_complaint": True}, "complaint"),
    ],
)
def test_risky_items_go_to_human_review(overrides, reason):
    decision = route(result(**overrides))
    assert decision.route == HUMAN_REVIEW
    assert reason in decision.reasons


def test_all_reasons_are_recorded():
    decision = route(result(confidence=0.2, urgency="high", is_complaint=True))
    assert decision.reasons == ["low_confidence", "high_urgency", "complaint"]


def test_threshold_is_configurable():
    assert route(result(confidence=0.7), threshold=0.8).route == HUMAN_REVIEW
    assert route(result(confidence=0.7), threshold=0.6).route == APPROVE_DRAFT


def test_confident_spam_is_quarantined_not_replied_to():
    decision = route(result(category="spam", draft_reply="", urgency="low", confidence=0.9))
    assert decision.route == SPAM_QUARANTINE


def test_uncertain_spam_goes_to_a_person():
    decision = route(result(category="spam", draft_reply="", urgency="low", confidence=0.4))
    assert decision.route == HUMAN_REVIEW


def test_drafts_are_always_marked():
    marked = mark_as_draft("Hello")
    assert marked.startswith(DRAFT_BANNER)
    assert mark_as_draft(marked) == marked  # idempotent
    assert mark_as_draft("") == ""


def test_end_to_end_outage_reaches_a_human():
    outcome = Triager(RuleBasedBackend()).triage(
        "Website down", "Our shop has been down since 9am and we're losing sales. Please help ASAP."
    )
    assert outcome.result.category == "support"
    assert outcome.result.urgency == "high"
    assert outcome.decision.route == HUMAN_REVIEW
    assert outcome.result.draft_reply.startswith(DRAFT_BANNER)


def test_end_to_end_complaint_reaches_a_human():
    outcome = Triager(RuleBasedBackend()).triage(
        "Still waiting", "I'm very disappointed: the bug I reported is still not fixed."
    )
    assert outcome.result.is_complaint
    assert outcome.decision.route == HUMAN_REVIEW


def test_negated_urgency_is_not_high():
    outcome = Triager(RuleBasedBackend()).triage("Slow site", "Not urgent, but the site has an error.")
    assert outcome.result.urgency != "high"
