import logging

import pytest

from triage.pipeline import Triager
from triage.backends import RuleBasedBackend
from triage.redact import get_logger, redact


@pytest.mark.parametrize(
    "text, expected",
    [
        ("mail kate@fictional-florists.example now", "mail [EMAIL] now"),
        ("first.last+tag@sub.example.co.uk", "[EMAIL]"),
        ("call 07700 900123", "call [PHONE]"),
        ("call +44 7700 900123 today", "call [PHONE] today"),
        ("office (01632) 960 001", "office [PHONE]"),
        ("ring 0117-496-0123", "ring [PHONE]"),
    ],
)
def test_redacts_emails_and_phones(text, expected):
    assert redact(text) == expected


@pytest.mark.parametrize("text", ["invoice INV-2041", "PO 55-1234", "paid on 3 March 2026", "£8,000 budget"])
def test_leaves_ordinary_numbers_alone(text):
    assert redact(text) == text


def test_logger_redacts_formatted_arguments(caplog):
    log = get_logger("triage.test")
    with caplog.at_level(logging.INFO, logger="triage.test"):
        log.info("from %s on %s", "kate@fictional-florists.example", "07700 900123")
    assert caplog.records[0].getMessage() == "from [EMAIL] on [PHONE]"
    assert "kate@" not in caplog.text


def test_pipeline_logs_contain_no_pii(caplog):
    with caplog.at_level(logging.INFO, logger="triage"):
        Triager(RuleBasedBackend()).triage(
            "Call me on 07700 900456", "Email dan@fictional-drinks.example about the site."
        )
    assert caplog.records, "pipeline should log"
    assert "07700" not in caplog.text
    assert "dan@" not in caplog.text
    assert "[PHONE]" in caplog.text
