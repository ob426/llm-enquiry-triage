import pytest
from conftest import valid_payload

from triage.schema import OUTPUT_JSON_SCHEMA, SchemaError, validate_result


def test_valid_payload_is_accepted(payload):
    result = validate_result(payload)
    assert result.category == "support"
    assert result.extracted.name == "Kate Testcase"
    assert result.extracted.company is None  # empty strings become None
    assert result.confidence == 0.9


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"category": "sales"}, "category"),
        ({"urgency": "critical"}, "urgency"),
        ({"confidence": 1.4}, "between 0 and 1"),
        ({"confidence": "high"}, "confidence must be a number"),
        ({"confidence": True}, "confidence must be a number"),
        ({"is_complaint": "no"}, "is_complaint"),
        ({"summary": "   "}, "summary"),
        ({"draft_reply": ""}, "only be empty for spam"),
        ({"extracted": "Kate"}, "extracted must be an object"),
        ({"unexpected": 1}, "unexpected fields"),
    ],
)
def test_invalid_fields_are_rejected(overrides, fragment):
    with pytest.raises(SchemaError) as err:
        validate_result(valid_payload(**overrides))
    assert fragment in str(err.value)


def test_missing_fields_are_listed():
    data = valid_payload()
    del data["urgency"], data["confidence"]
    with pytest.raises(SchemaError) as err:
        validate_result(data)
    assert "urgency" in str(err.value) and "confidence" in str(err.value)


def test_non_dict_is_rejected():
    with pytest.raises(SchemaError):
        validate_result(["support"])


def test_spam_may_have_empty_draft():
    result = validate_result(valid_payload(category="spam", draft_reply=""))
    assert result.draft_reply == ""


def test_summary_is_forced_to_one_line():
    result = validate_result(valid_payload(summary="Line one\nline two"))
    assert result.summary == "Line one line two"


def test_llm_schema_matches_validator_fields():
    assert set(OUTPUT_JSON_SCHEMA["required"]) == set(OUTPUT_JSON_SCHEMA["properties"])
    assert OUTPUT_JSON_SCHEMA["additionalProperties"] is False
