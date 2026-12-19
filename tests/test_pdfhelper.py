from __future__ import annotations

from pathlib import Path
import pytest

import src.pdfhelper as pdfhelper


class FakePage:
    def __init__(self, text: str | None) -> None:
        self._text = text

    def extract_text(self) -> str | None:
        return self._text


class FakePdfReader:
    def __init__(self, pages: list[FakePage]) -> None:
        self.pages = pages


def test_extract_text_from_pdf_joins_non_empty_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake bytes")

    fake_reader = FakePdfReader(
        [
            FakePage("  Page 1 text  "),
            FakePage("   "),
            FakePage(None),
            FakePage("Page 4 text"),
        ]
    )
    monkeypatch.setattr(pdfhelper, "PdfReader", lambda _path: fake_reader)

    result = pdfhelper.extract_text_from_pdf(pdf_file)
    assert result == "Page 1 text\n\nPage 4 text"


def test_extract_text_from_pdf_respects_max_pages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_file = tmp_path / "multi.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake bytes")

    fake_reader = FakePdfReader(
        [
            FakePage("First"),
            FakePage("Second"),
            FakePage("Third"),
        ]
    )
    monkeypatch.setattr(pdfhelper, "PdfReader", lambda _path: fake_reader)

    result = pdfhelper.extract_text_from_pdf(pdf_file, max_pages=2)
    assert result == "First\n\nSecond"


def test_extract_text_from_pdf_missing_file_raises(tmp_path: Path) -> None:
    missing_file = tmp_path / "does_not_exist.pdf"

    with pytest.raises(FileNotFoundError, match="PDF file not found"):
        pdfhelper.extract_text_from_pdf(missing_file)


def test_extract_text_from_pdf_scanned_or_empty_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf_file = tmp_path / "scanned.pdf"
    pdf_file.write_bytes(b"%PDF-1.4 fake bytes")

    fake_reader = FakePdfReader([FakePage(""), FakePage("   "), FakePage(None)])
    monkeypatch.setattr(pdfhelper, "PdfReader", lambda _path: fake_reader)

    with pytest.raises(ValueError, match="No selectable text found"):
        pdfhelper.extract_text_from_pdf(pdf_file)