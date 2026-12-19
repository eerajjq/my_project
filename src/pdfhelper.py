from __future__ import annotations
from pathlib import Path
from pypdf import PdfReader

def extract_text_from_pdf(pdf_path: str | Path, *, max_pages: int | None = None) -> str:
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    reader = PdfReader(str(path))
    pages = reader.pages[:max_pages] if max_pages is not None else reader.pages

    page_texts: list[str] = []
    for page in pages:
        extracted = (page.extract_text() or "").strip()
        if extracted:
            page_texts.append(extracted)

    combined = "\n\n".join(page_texts).strip()
    if not combined:
        raise ValueError(
            f"No selectable text found in '{path.name}'. It may be a scanned/image-only PDF."
        )

    return combined