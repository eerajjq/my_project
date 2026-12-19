from __future__ import annotations
from dataclasses import dataclass

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError

from src.pdfhelper import extract_text_from_pdf

# Resolve .env relative to my_project root regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env", override=True)

DEFAULT_MODEL = "gpt-4o-mini"

@dataclass
class PdfClassificationResult:
    file_name: str
    path: Path
    document: ExtractedDocument | None = None
    error: str | None = None

def classify_pdf_dir(
    pdf_dir: str | Path,
    *,
    recursive: bool = False,
    max_pages: int | None = None,
    model: str = DEFAULT_MODEL,
    client: OpenAI | None = None,
    fail_fast: bool = False,
) -> list[PdfClassificationResult]:
    directory = Path(pdf_dir)
    if not directory.is_dir():
        raise NotADirectoryError(f"PDF directory not found: {directory}")

    pattern = "**/*.pdf" if recursive else "*.pdf"
    pdf_files = sorted(
        p for p in directory.glob(pattern) if p.is_file() and p.suffix.lower() == ".pdf"
    )

    active_client = client or build_client()
    results: list[PdfClassificationResult] = []

    for pdf_path in pdf_files:
        try:
            doc = extract_document_from_pdf(
                pdf_path,
                max_pages=max_pages,
                model=model,
                client=active_client,
            )
            results.append(
                PdfClassificationResult(
                    file_name=pdf_path.name,
                    path=pdf_path,
                    document=doc,
                )
            )
        except Exception as exc:
            if fail_fast:
                raise
            results.append(
                PdfClassificationResult(
                    file_name=pdf_path.name,
                    path=pdf_path,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )

    return results

def extract_document_from_pdf(
    pdf_path: str | Path,
    *,
    max_pages: int | None = None,
    model: str = DEFAULT_MODEL,
    client: OpenAI | None = None,
) -> ExtractedDocument:
    text = extract_text_from_pdf(pdf_path, max_pages=max_pages)
    return extract_document(text, model=model, client=client)

class ExtractedDocument(BaseModel):
    title: str = Field(..., min_length=1, description="Concise title of the document")
    doc_type: Literal["invoice", "memo", "report", "other"] = Field(
        ..., description="High-level classification of the source text"
    )
    summary: str = Field(
        ..., min_length=10, max_length=400, description="Brief factual summary"
    )
    key_points: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Up to five key takeaways from the document",
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0"
    )

def build_client(api_key: str | None = None) -> OpenAI:
    resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Add it to .env in the project root or pass api_key."
        )    
    return OpenAI(api_key=resolved_key)

def extract_document(
        text: str,
        *,
        model: str = DEFAULT_MODEL,
        client: OpenAI | None = None,
) -> ExtractedDocument:
    if not text or not text.strip():
        raise ValueError("Input document text cannot be empty.")

    active_client = client or build_client()
    response = active_client.responses.parse(
        model= model,
        input=[
            {
                "role": "system",
                "content": (
                    "Extract structured fields accurately from the user document. "
                    "Do not invent facts not supported by the text."
                ),
            },
            {"role": "user", "content": text},
        ],
        text_format=ExtractedDocument,
    )

    parsed = response.output_parsed
    if parsed is None:
        raise ValueError("Model returned no parsed structured output.")

    try:
        return ExtractedDocument.model_validate(parsed)
    except ValidationError as exc:
        raise ValueError(f"Extracted payload failed Pydantic validation: {exc}") from exc

