from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.extractor import (
    DEFAULT_MODEL,
    classify_pdf_dir,
    extract_document,
    extract_document_from_pdf,
)
from src.pdfhelper import extract_text_from_pdf

EVAL_FILE = Path(__file__).resolve().parent / "week-01-cases.jsonl"


def load_cases(path: Path = EVAL_FILE) -> list[dict]:
    cases: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _print_pdf_doc(label: str, doc) -> None:
    print(f"PDF: {label}")
    print(f"Title: {doc.title}")
    print(f"Doc Type: {doc.doc_type} (conf={doc.confidence:.2f})")
    print(f"Summary: {doc.summary}")
    print(f"Key Points: {doc.key_points}")


def run_eval_cases(eval_cases: list[dict], *, model: str = DEFAULT_MODEL) -> None:
    passed = 0
    total = len(eval_cases)
    print(f"Running {total} eval cases on model='{model}'...\n")

    for case in eval_cases:
        case_id = case["id"]
        try:
            doc = extract_document(case["text"], model=model)
            type_ok = doc.doc_type == case["expected_doc_type"]

            combined_text = (doc.summary + " " + " ".join(doc.key_points)).lower()
            missing_terms = [
                term
                for term in case["must_contain_terms"]
                if term.lower() not in combined_text
            ]
            terms_ok = len(missing_terms) == 0

            if type_ok and terms_ok:
                passed += 1
                print(
                    f"[PASS] {case_id}: doc_type={doc.doc_type} "
                    f"(conf={doc.confidence:.2f})"
                )
            else:
                print(
                    f"[FAIL] {case_id}: expected={case['expected_doc_type']}, "
                    f"got={doc.doc_type}, missing_terms={missing_terms}"
                )
        except Exception as exc:
            print(f"[ERROR] {case_id}: {type(exc).__name__}: {exc}")

    pct = f"{passed / total:.0%}" if total else "n/a"
    print(f"\nScore: {passed}/{total} ({pct})")


def run_eval(
    *,
    eval_file: Path | None = None,
    cases: list[dict] | None = None,
    pdf_path: str | Path | None = None,
    recursive: bool = False,
    max_pages: int | None = None,
    model: str = DEFAULT_MODEL,
) -> None:
    # 1. Explicit in-memory cases or CLI eval file take highest precedence
    if cases is not None:
        run_eval_cases(cases, model=model)
        return

    if eval_file is not None:
        run_eval_cases(load_cases(eval_file), model=model)
        return

    # 2. Next, classify a single PDF file or a directory of PDFs
    if pdf_path is not None:
        target = Path(pdf_path)
        if target.is_dir():
            batch = classify_pdf_dir(
                target,
                recursive=recursive,
                max_pages=max_pages,
                model=model,
            )
            ok_count = 0
            for item in batch:
                if item.document is not None:
                    ok_count += 1
                    doc = item.document
                    print(
                        f"[OK] {item.file_name}: doc_type={doc.doc_type} "
                        f"(conf={doc.confidence:.2f}) — {doc.title}"
                    )
                else:
                    print(f"[ERR] {item.file_name}: {item.error}")
            print(f"\nClassified: {ok_count}/{len(batch)} PDFs")
            return

        if not target.is_file():
            raise FileNotFoundError(f"PDF file or directory not found: {target}")

        # Exercises extract_text_from_pdf directly before classifying
        _ = extract_text_from_pdf(target, max_pages=max_pages)
        doc = extract_document_from_pdf(target, max_pages=max_pages, model=model)
        _print_pdf_doc(target.name, doc)
        return

    # 3. Default fallback: standard JSONL eval dataset
    run_eval_cases(load_cases(EVAL_FILE), model=model)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run document evals or classify a PDF file or directory."
    )
    parser.add_argument(
        "--eval-file",
        type=Path,
        default=None,
        help="Path to a custom .jsonl eval file (overrides --pdf)",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=None,
        help="Path to a PDF file or folder of PDFs to extract and classify",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recurse into subdirectories when --pdf points to a directory",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=None,
        help="Optional page limit for PDF text extraction",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help="OpenAI model name",
    )
    args = parser.parse_args()

    run_eval(
        eval_file=args.eval_file,
        pdf_path=args.pdf,
        recursive=args.recursive,
        max_pages=args.max_pages,
        model=args.model,
    )


if __name__ == "__main__":
    main()