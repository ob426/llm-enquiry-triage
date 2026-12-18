"""The Claude backend with the Anthropic client mocked: no network, no API key needed."""

import pytest
from conftest import fake_client, fake_response, valid_payload

from triage.backends import BackendError, BackendUnavailable, ClaudeBackend, Enquiry
from triage.backends.claude import DEFAULT_MODEL
from triage.pipeline import Triager
from triage.routing import HUMAN_REVIEW
from triage.schema import DRAFT_BANNER, OUTPUT_JSON_SCHEMA

ENQUIRY = Enquiry("Contact form not sending", "It stopped working this week.\n\nThanks,\nKate Testcase")


class FakeAPIStatusError(Exception):
    status_code = 529


def test_request_uses_structured_output_and_configured_model(payload):
    client = fake_client(fake_response(payload))
    backend = ClaudeBackend(model="my-model", client=client)
    assert backend.classify(ENQUIRY) == payload

    call = client.messages.calls[0]
    assert call["model"] == "my-model"
    assert call["output_config"]["format"] == {"type": "json_schema", "schema": OUTPUT_JSON_SCHEMA}
    assert "<enquiry>" in call["messages"][0]["content"]


def test_default_model(monkeypatch):
    monkeypatch.delenv("TRIAGE_MODEL", raising=False)
    assert ClaudeBackend(client=object()).model == DEFAULT_MODEL == "claude-sonnet-5-5"


def test_model_from_environment(monkeypatch):
    monkeypatch.setenv("TRIAGE_MODEL", "env-model")
    assert ClaudeBackend(client=object()).model == "env-model"


def test_missing_key_makes_backend_unavailable(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(BackendUnavailable):
        ClaudeBackend().classify(ENQUIRY)


@pytest.mark.parametrize(
    "response, message",
    [
        (fake_response(stop_reason="refusal", text=""), "refusal"),
        (fake_response(stop_reason="max_tokens", text="{"), "truncated"),
        (fake_response(text="not json"), "not valid JSON"),
    ],
)
def test_bad_responses_raise_backend_error(response, message):
    backend = ClaudeBackend(client=fake_client(response))
    with pytest.raises(BackendError, match=message):
        backend.classify(ENQUIRY)


def test_api_error_is_wrapped():
    backend = ClaudeBackend(client=fake_client(error=FakeAPIStatusError("overloaded")))
    with pytest.raises(BackendError, match="HTTP 529"):
        backend.classify(ENQUIRY)


def test_pipeline_falls_back_to_rules_on_api_error():
    backend = ClaudeBackend(client=fake_client(error=ConnectionError("network down")))
    outcome = Triager(backend).triage(ENQUIRY.subject, ENQUIRY.body)
    assert outcome.fell_back is True
    assert outcome.backend_used == "rules"
    # An unexpected LLM failure always puts a person in the loop.
    assert outcome.decision.route == HUMAN_REVIEW
    assert "llm_failed" in outcome.decision.reasons


def test_pipeline_falls_back_on_schema_violation():
    bad = valid_payload(category="sales")
    outcome = Triager(ClaudeBackend(client=fake_client(fake_response(bad)))).triage("Hi", "Hello there")
    assert outcome.fell_back is True
    assert "category" in outcome.fallback_reason
    assert outcome.decision.route == HUMAN_REVIEW


def test_pipeline_without_key_uses_rules_quietly(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    outcome = Triager(ClaudeBackend()).triage("Invoice INV-1", "Could you resend invoice INV-1?")
    assert outcome.fell_back is True
    assert outcome.backend_used == "rules"
    assert "llm_failed" not in outcome.decision.reasons
    assert outcome.result.category == "billing"


def test_successful_claude_result_is_routed_and_marked_as_draft(payload):
    outcome = Triager(ClaudeBackend(client=fake_client(fake_response(payload)))).triage("s", "b")
    assert outcome.fell_back is False
    assert outcome.backend_used == "claude"
    assert outcome.result.draft_reply.startswith(DRAFT_BANNER)
