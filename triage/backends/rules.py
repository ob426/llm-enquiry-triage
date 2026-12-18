"""A transparent keyword and regex baseline.

Every decision this backend makes can be traced to a word list in this file. It is
the offline baseline for evaluation and the fallback when the LLM is unavailable.
"""

from __future__ import annotations

import re
from typing import Any

from .base import Enquiry, TriageBackend

CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "new_project": (
        "quote", "proposal", "new website", "redesign", "build us", "build a",
        "looking for an agency", "looking for a partner to build", "scope", "budget",
        "tender", "rfp", "hire you", "would like to commission", "new project",
        "help us build", "develop", "chatbot", "dashboard", "automation",
    ),
    "support": (
        "not working", "error", "broken", "bug", "can't log in", "cannot log in",
        "can't access", "down", "issue", "problem", "crash",
        "stopped", "fix", "password reset", "not loading", "blank page", "failing",
    ),
    "billing": (
        "invoice", "payment", "refund", "charged", "billing", "receipt", "vat",
        "overdue", "direct debit", "purchase order", "credit note", "price increase",
        "subscription", "paid twice", "remittance",
    ),
    "partnership": (
        "partnership", "partner with", "collaborat*", "referral", "white label",
        "white-label", "resell", "co-market", "joint", "affiliate", "sponsor",
    ),
    "spam": (
        "seo", "guaranteed", "crypto", "bitcoin", "winner", "click here",
        "limited time", "backlinks", "100% free", "congratulations", "claim your",
        "lottery", "first page of google", "act now", "wire transfer", "gift card",
    ),
    "other": (
        "job", "vacancy", "internship", "cv", "press", "journalist", "survey",
        "student", "dissertation", "work experience", "speak at", "podcast",
        "change of address", "out of office",
    ),
}

HIGH_URGENCY = (
    "urgent", "asap", "immediately", "as soon as possible", "outage", "down", "critical", "emergency", "legal action", "losing sales",
    "losing money", "all our customers", "today",
)
MEDIUM_URGENCY = (
    "this week", "by friday", "by monday", "soon", "deadline", "by the end of",
    "next week", "overdue", "within two weeks", "quickly",
)
COMPLAINT_WORDS = (
    "complaint", "unacceptable", "disappointed", "unhappy", "not happy",
    "frustrated", "escalate", "terrible", "poor service", "still waiting",
    "third time", "fed up",
)

NAME_SIGNOFF_RE = re.compile(
    r"(?:thanks|thank you|best|regards|kind regards|best wishes|cheers|many thanks)"
    r"[,!.]?\s*\n+\s*([A-Z][a-z]+(?:[ -][A-Z][a-z]+){0,2})\s*(?:\n|$)",
    re.IGNORECASE,
)
NAME_INTRO_RE = re.compile(r"\b(?:my name is|i'm|i am|this is)\s+([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
COMPANY_RE = re.compile(
    r"\b([A-Z][\w&'-]*(?:[ ][A-Z][\w&'-]*){0,4}[ ](?:Ltd|Limited|LLP|plc|Co|CIC|Group|Studio|Studios|Partners))\b"
)
DEADLINE_RE = re.compile(
    r"\b(?:by|before|ahead of|no later than)\s+"
    r"((?:the\s+)?(?:end of (?:the )?(?:week|month|quarter|[A-Z][a-z]+)"
    r"|(?:mon|tues|wednes|thurs|fri|satur|sun)day"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Z][a-z]+"
    r"|[A-Z][a-z]+\s+\d{1,2}(?:st|nd|rd|th)?"
    r"|tomorrow|tonight|next week))",
    re.IGNORECASE,
)

NEXT_ACTIONS = {
    "new_project": "Book a discovery call and ask for scope, budget and timeline.",
    "support": "Log a support ticket and ask for steps to reproduce, screenshots and affected users.",
    "billing": "Check the account in the finance system and confirm the invoice details.",
    "partnership": "Forward to the director responsible for partnerships for a yes/no decision.",
    "spam": "No reply. Leave in the spam quarantine.",
    "other": "Read and forward to the most relevant person.",
}

DRAFT_BODIES = {
    "new_project": (
        "Thank you for getting in touch about your project. We'd be glad to learn more. "
        "Could you share a little about the scope, your timeline and any budget you have in mind? "
        "We can then suggest a short discovery call."
    ),
    "support": (
        "Thank you for letting us know. We're sorry for the trouble. "
        "So we can look into this quickly, could you send the steps that led to the problem, "
        "any error message and roughly when it started?"
    ),
    "billing": (
        "Thank you for your message about billing. We're checking the details on your account "
        "and will come back to you with an answer shortly."
    ),
    "partnership": (
        "Thank you for your interest in working together. We'll review your proposal "
        "and come back to you once the right person has had a chance to look at it."
    ),
    "other": (
        "Thank you for your message. We've passed it to the right person, "
        "who will reply as soon as they can."
    ),
}


NEGATED_URGENCY_RE = re.compile(r"\b(?:not|isn't|no)\s+(?:urgent|an emergency|critical)\b")


def _hits(text: str, words: tuple[str, ...]) -> list[str]:
    """Whole-word matches; a trailing '*' marks a prefix (e.g. 'collaborat*')."""
    found = []
    for w in words:
        pattern = re.escape(w[:-1]) if w.endswith("*") else re.escape(w) + r"(?!\w)"
        if re.search(r"(?<!\w)" + pattern, text):
            found.append(w)
    return found


def _score_categories(subject: str, body: str) -> dict[str, float]:
    scores = {}
    for category, words in CATEGORY_KEYWORDS.items():
        # A keyword in the subject line is a stronger signal than one in the body.
        scores[category] = 2.0 * len(_hits(subject, words)) + 1.0 * len(_hits(body, words))
    return scores


def _confidence(top: float, second: float) -> float:
    if top <= 0:
        return 0.3
    share = top / (top + second)
    strength = min(1.0, 0.5 + 0.15 * top)
    return round(min(0.95, share * strength), 2)


def _extract(text: str) -> dict[str, str]:
    name = ""
    if m := NAME_SIGNOFF_RE.search(text):
        name = m.group(1)
    elif m := NAME_INTRO_RE.search(text):
        name = m.group(1)
    company = m.group(1) if (m := COMPANY_RE.search(text)) else ""
    deadline = m.group(1) if (m := DEADLINE_RE.search(text)) else ""
    return {"name": name, "company": company, "deadline": deadline}


class RuleBasedBackend(TriageBackend):
    name = "rules"

    def classify(self, enquiry: Enquiry) -> dict[str, Any]:
        subject = enquiry.subject.lower()
        body = enquiry.body.lower()
        text = f"{subject}\n{body}"

        scores = _score_categories(subject, body)
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        (category, top), (_, second) = ranked[0], ranked[1]
        if top == 0:
            category = "other"
        confidence = _confidence(top, second)

        extracted = _extract(f"{enquiry.subject}\n{enquiry.body}")
        urgency_text = NEGATED_URGENCY_RE.sub(" ", text)
        if category == "spam":
            urgency = "low"
        elif _hits(urgency_text, HIGH_URGENCY):
            urgency = "high"
        elif _hits(urgency_text, MEDIUM_URGENCY) or extracted["deadline"]:
            urgency = "medium"  # any stated deadline makes an enquiry at least medium
        else:
            urgency = "low"

        is_complaint = category != "spam" and bool(_hits(text, COMPLAINT_WORDS))

        if category == "spam":
            draft = ""
        else:
            greeting = f"Hi {extracted['name'].split()[0]}," if extracted["name"] else "Hello,"
            draft = f"{greeting}\n\n{DRAFT_BODIES[category]}\n\nKind regards"

        label = category.replace("_", " ")
        subject_line = " ".join(enquiry.subject.split())[:120] or "(no subject)"
        return {
            "category": category,
            "urgency": urgency,
            "is_complaint": is_complaint,
            "summary": f"{label.capitalize()} enquiry: {subject_line}",
            "extracted": extracted,
            "next_action": NEXT_ACTIONS[category],
            "draft_reply": draft,
            "confidence": confidence,
        }
