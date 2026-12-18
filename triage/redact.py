"""PII-aware logging: redact email addresses and phone numbers before anything is logged."""

from __future__ import annotations

import logging
import re

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# UK and international formats: +44 7700 900123, 07700 900123, (01632) 960 001,
# 0117-496-0123. Requires at least 9 digits so dates and order numbers survive.
PHONE_RE = re.compile(r"(?<![\w])(?:\+\d{1,3}[\s.-]?)?(?:\(?\d{2,5}\)?[\s.-]?){2,4}\d{2,4}(?![\w])")


def _redact_phone(match: re.Match[str]) -> str:
    digits = sum(ch.isdigit() for ch in match.group(0))
    return "[PHONE]" if digits >= 9 else match.group(0)


def redact(text: str) -> str:
    """Replace email addresses and phone numbers with placeholders."""
    if not text:
        return text
    text = EMAIL_RE.sub("[EMAIL]", text)
    return PHONE_RE.sub(_redact_phone, text)


class RedactingFilter(logging.Filter):
    """Logging filter that redacts the fully formatted message of every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        record.msg = redact(message)
        record.args = None
        return True


def get_logger(name: str = "triage") -> logging.Logger:
    """Return a logger whose records are always redacted, whatever handler is attached."""
    logger = logging.getLogger(name)
    if not any(isinstance(f, RedactingFilter) for f in logger.filters):
        logger.addFilter(RedactingFilter())
    return logger
