import json
from types import SimpleNamespace

import pytest


def valid_payload(**overrides):
    payload = {
        "category": "support",
        "urgency": "medium",
        "is_complaint": False,
        "summary": "Contact form has stopped sending messages.",
        "extracted": {"name": "Kate Testcase", "company": "", "deadline": "this week"},
        "next_action": "Log a support ticket.",
        "draft_reply": "Hi Kate,\n\nThanks for letting us know.",
        "confidence": 0.9,
    }
    payload.update(overrides)
    return payload


class FakeMessages:
    """Stands in for client.messages; records calls and returns or raises what it is told."""

    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


def fake_response(payload=None, text=None, stop_reason="end_turn"):
    body = text if text is not None else json.dumps(payload)
    return SimpleNamespace(
        stop_reason=stop_reason,
        content=[SimpleNamespace(type="text", text=body)],
    )


def fake_client(response=None, error=None):
    return SimpleNamespace(messages=FakeMessages(response=response, error=error))


@pytest.fixture
def payload():
    return valid_payload()
