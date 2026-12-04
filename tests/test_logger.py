"""Unit tests for the structured stderr logger."""

import json
from io import StringIO

from genoformer.logger import StructuredLogger


def test_json_logging_includes_required_fields() -> None:
    buffer = StringIO()
    logger = StructuredLogger("genoformer.test", level="INFO", log_format="json", stream=buffer)

    logger.info("Loaded manifest", loci=650000)

    record = json.loads(buffer.getvalue().strip())
    assert record["level"] == "INFO"
    assert record["component"] == "genoformer.test"
    assert record["message"] == "Loaded manifest"
    assert record["fields"] == {"loci": 650000}
    assert "timestamp" in record


def test_sensitive_fields_are_redacted() -> None:
    buffer = StringIO()
    logger = StructuredLogger("genoformer.test", stream=buffer)
    sensitive_field = "api_token"
    expected_mask = "[REDACTED]"

    logger.warning("Auth check", **{sensitive_field: "placeholder-value", "cohort": "1000G"})

    record = json.loads(buffer.getvalue().strip())
    assert record["fields"][sensitive_field] == expected_mask
    assert record["fields"]["cohort"] == "1000G"


def test_level_filtering_and_text_format() -> None:
    buffer = StringIO()
    logger = StructuredLogger("genoformer.test", level="WARNING", log_format="text", stream=buffer)

    logger.info("Ignored info message")
    assert buffer.getvalue() == ""

    logger.error("Failed parse", line=42)
    output = buffer.getvalue()
    assert "[ERROR] genoformer.test: Failed parse line=42" in output
