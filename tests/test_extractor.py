from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.extractor import ExtractedDocument, extract_document

class FakeResponsesAPI:
    def __init__(self, parsed_payload: ExtractedDocument | dict) -> None:
        self.parsed_payload = parsed_payload

    def parse(self, **kwargs):
        return SimpleNamespace(output_parsed=self.parsed_payload)

class FakeOpenAIClient:
    def __init__(self, parsed_payload: ExtractedDocument | dict) -> None:
        self.responses = FakeResponsesAPI(parsed_payload)

def test_extract_document_valid_payload():
    sample_doc = ExtractedDocument(
        title="Q4 Infrastructure Memo",
        doc_type="memo",
        summary="Consolidates legacy services and defines rollout milestones for Q4.",
        key_points=["Consolidate legacy services", "Track rollout milestones"],
        confidence=0.92,
    )
    client = FakeOpenAIClient(sample_doc)

    result = extract_document("Memo: Consolidate legacy services in Q4.", client=client)

    assert isinstance(result, ExtractedDocument)
    assert result.doc_type == "memo"
    assert 0.0 <= result.confidence <= 1.0
    assert result.title == "Q4 Infrastructure Memo"

def test_extract_document_rejects_invalid_confidence():
    bad_payload = {
        "title": "Bad Score Doc",
        "doc_type": "report",
        "summary": "Confidence score outside allowed range should fail validation.",
        "key_points": ["Out of range confidence"],
        "confidence": 1.45,
    }
    client = FakeOpenAIClient(bad_payload)

    with pytest.raises((ValidationError, ValueError)):
        extract_document("Report text with invalid score.", client=client)


def test_extract_document_rejects_blank_input():
    client = FakeOpenAIClient({})

    with pytest.raises(ValueError, match="cannot be empty"):
        extract_document("   ", client=client)


@pytest.mark.skipif(
    os.environ.get("RUN_LIVE_TESTS") != "1",
    reason="Set RUN_LIVE_TESTS=1 to run live OpenAI API test.",
)
def test_extract_document_live_smoke():
    result = extract_document(
        "Memo: Engineering team will standardize Python formatting and add unit tests this sprint."
    )
    assert isinstance(result, ExtractedDocument)
    assert result.doc_type in {"invoice", "memo", "report", "other"}       
