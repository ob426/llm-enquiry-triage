"""The structured result every backend must produce, and the validator that enforces it.

Both backends return a plain dict. Nothing downstream trusts that dict until it has
passed `validate_result`, which either returns a `TriageResult` or raises
`SchemaError` with every problem it found.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

CATEGORIES = ("new_project", "support", "billing", "partnership", "spam", "other")
URGENCIES = ("low", "medium", "high")

DRAFT_BANNER = "[DRAFT - requires human approval before sending]"

MAX_SUMMARY_CHARS = 200
MAX_DRAFT_CHARS = 2000

# JSON Schema handed to the LLM as its output format. Absent extracted fields are
# returned as empty strings, which the validator converts to None.
OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": list(CATEGORIES)},
        "urgency": {"type": "string", "enum": list(URGENCIES)},
        "is_complaint": {"type": "boolean"},
        "summary": {"type": "string"},
        "extracted": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "company": {"type": "string"},
                "deadline": {"type": "string"},
            },
            "required": ["name", "company", "deadline"],
            "additionalProperties": False,
        },
        "next_action": {"type": "string"},
        "draft_reply": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": [
        "category",
        "urgency",
        "is_complaint",
        "summary",
        "extracted",
        "next_action",
        "draft_reply",
        "confidence",
    ],
    "additionalProperties": False,
}


class SchemaError(ValueError):
    """Raised when a backend's output does not match the expected structure."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems))


@dataclass
class ExtractedFields:
    name: str | None = None
    company: str | None = None
    deadline: str | None = None


@dataclass
class TriageResult:
    category: str
    urgency: str
    is_complaint: bool
    summary: str
    extracted: ExtractedFields = field(default_factory=ExtractedFields)
    next_action: str = ""
    draft_reply: str = ""
    confidence: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _optional_str(value: Any, key: str, problems: list[str]) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        problems.append(f"extracted.{key} must be a string or null")
        return None
    value = value.strip()
    return value or None


def validate_result(data: Any) -> TriageResult:
    """Check a raw backend output and return a typed `TriageResult`.

    Collects every problem rather than stopping at the first, so a failing LLM
    response can be logged with a useful explanation.
    """
    if not isinstance(data, dict):
        raise SchemaError(["result must be a JSON object"])

    problems: list[str] = []
    missing = [k for k in OUTPUT_JSON_SCHEMA["required"] if k not in data]
    if missing:
        problems.append(f"missing fields: {', '.join(missing)}")
    unexpected = sorted(set(data) - set(OUTPUT_JSON_SCHEMA["properties"]))
    if unexpected:
        problems.append(f"unexpected fields: {', '.join(unexpected)}")

    category = data.get("category")
    if category not in CATEGORIES:
        problems.append(f"category must be one of {CATEGORIES}, got {category!r}")

    urgency = data.get("urgency")
    if urgency not in URGENCIES:
        problems.append(f"urgency must be one of {URGENCIES}, got {urgency!r}")

    is_complaint = data.get("is_complaint")
    if not isinstance(is_complaint, bool):
        problems.append("is_complaint must be a boolean")

    summary = data.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        problems.append("summary must be a non-empty string")
    else:
        summary = " ".join(summary.split())  # force a single line
        if len(summary) > MAX_SUMMARY_CHARS:
            problems.append(f"summary longer than {MAX_SUMMARY_CHARS} characters")

    next_action = data.get("next_action")
    if not isinstance(next_action, str) or not next_action.strip():
        problems.append("next_action must be a non-empty string")

    draft = data.get("draft_reply")
    if not isinstance(draft, str):
        problems.append("draft_reply must be a string")
    elif len(draft) > MAX_DRAFT_CHARS:
        problems.append(f"draft_reply longer than {MAX_DRAFT_CHARS} characters")
    elif not draft.strip() and category != "spam":
        problems.append("draft_reply may only be empty for spam")

    confidence = data.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        problems.append("confidence must be a number")
    elif not 0.0 <= float(confidence) <= 1.0:
        problems.append("confidence must be between 0 and 1")

    raw_extracted = data.get("extracted")
    extracted = ExtractedFields()
    if not isinstance(raw_extracted, dict):
        problems.append("extracted must be an object")
    else:
        extracted = ExtractedFields(
            name=_optional_str(raw_extracted.get("name"), "name", problems),
            company=_optional_str(raw_extracted.get("company"), "company", problems),
            deadline=_optional_str(raw_extracted.get("deadline"), "deadline", problems),
        )

    if problems:
        raise SchemaError(problems)

    return TriageResult(
        category=category,
        urgency=urgency,
        is_complaint=is_complaint,
        summary=summary,
        extracted=extracted,
        next_action=next_action.strip(),
        draft_reply=draft.strip(),
        confidence=round(float(confidence), 3),
    )
