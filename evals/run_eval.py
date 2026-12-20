from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from src.extractor import (
    DEFAULT_MODEL,
    classify_pdf_dir,
    extract_document_from_pdf,
    extract_document_with_telemetry,
)
from src.pdfhelper import extract_text_from_pdf

EVAL_FILE = Path(__file__).resolve().parent / "week-01-cases.jsonl"
DEFAULT_RESULTS_FILE = Path(__file__).resolve().parent / "results" / "week-01-baseline.jsonl"


def load_cases(path: Path = EVAL_FILE) -> list[dict]:
    cases: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def _append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _print_pdf_doc(label: str, doc) -> None:
    print(f"PDF: {label}")
    print(f"Title: {doc.title}")
    print(f"Doc Type: {doc.doc_type} (conf={doc.confidence:.2f})")
    print(f"Summary: {doc.summary}")
    print(f"Key Points: {doc.key_points}")


def run_eval_cases(
    eval_cases: list[dict],
    *,
    model: str = DEFAULT_MODEL,
    out_file: Path | None = None,
) -> None:
    total = len(eval_cases)
    schema_ok_count = 0
    type_ok_count = 0
    terms_ok_count = 0
    error_count = 0
    run_id = datetime.now(timezone.utc).isoformat()

    print(f"Running {total} eval cases on model='{model}'...\n")

    for case in eval_cases:
        case_id = case["id"]
        expected_type = case["expected_doc_type"]
        must_contain = case.get("must_contain_terms", [])
        record: dict = {
            "run_id": run_id,
            "case_id": case_id,
            "model": model,
            "expected_doc_type": expected_type,
            "actual_doc_type": None,
            "confidence": None,
            "schema_ok": False,
            "type_ok": False,
            "terms_ok": False,
            "missing_terms": list(must_contain),
            "input_tokens": None,
            "output_tokens": None,
            "latency_ms": None,
            "error": None,
        }

        try:
            outcome = extract_document_with_telemetry(case["text"], model=model)
            doc = outcome.document
            tel = outcome.telemetry

            record["schema_ok"] = True
            schema_ok_count += 1

            record["actual_doc_type"] = doc.doc_type
            record["confidence"] = doc.confidence
            record["input_tokens"] = tel.input_tokens
            record["output_tokens"] = tel.output_tokens
            record["latency_ms"] = tel.latency_ms

            type_ok = doc.doc_type == expected_type
            record["type_ok"] = type_ok
            if type_ok:
                type_ok_count += 1

            combined_text = (doc.summary + " " + " ".join(doc.key_points)).lower()
            missing_terms = [t for t in must_contain if t.lower() not in combined_text]
            terms_ok = len(missing_terms) == 0
            record["terms_ok"] = terms_ok
            record["missing_terms"] = missing_terms
            if terms_ok:
                terms_ok_count += 1

            status = "PASS" if (type_ok and terms_ok) else "FAIL"
            print(
                f"[{status}] {case_id}: expected={expected_type}, got={doc.doc_type} "
                f"(conf={doc.confidence:.2f}, {tel.latency_ms:.0f}ms, missing={missing_terms})"
            )
        except Exception as exc:
            error_count += 1
            record["error"] = f"{type(exc).__name__}: {exc}"
            print(f"[ERROR] {case_id}: {record['error']}")

        if out_file is not None:
            _append_jsonl(out_file, record)

    denom = total or 1
    print(
        f"\nSummary ({total} cases): "
        f"schema={schema_ok_count}/{total} ({schema_ok_count / denom:.0%}) | "
        f"type={type_ok_count}/{total} ({type_ok_count / denom:.0%}) | "
        f"terms={terms_ok_count}/{total} ({terms_ok_count / denom:.0%}) | "
        f"errors={error_count}"
    )


def run_eval(
    *,
    eval_file: Path | None = None,
    cases: list[dict] | None = None,
    pdf_path: str | Path | None = None,
    recursive: bool = False,
    max_pages: int | None = None,
    model: str = DEFAULT_MODEL,
    out_file: Path | None = None,
) -> None:
    if cases is not None:
        run_eval_cases(cases, model=model, out_file=out_file)
        return

    if eval_file is not None:
        run_eval_cases(load_cases(eval_file), model=model, out_file=out_file)
        return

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

        _ = extract_text_from_pdf(target, max_pages=max_pages)
        doc = extract_document_from_pdf(target, max_pages=max_pages, model=model)
        _print_pdf_doc(target.name, doc)
        return

    run_eval_cases(load_cases(EVAL_FILE), model=model, out_file=out_file)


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
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSONL path to append per-case metrics and telemetry",
    )
    args = parser.parse_args()

    run_eval(
        eval_file=args.eval_file,
        pdf_path=args.pdf,
        recursive=args.recursive,
        max_pages=args.max_pages,
        model=args.model,
        out_file=args.out,
    )


if __name__ == "__main__":
    main()