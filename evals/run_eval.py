from __future__ import annotations

import json
from pathlib import Path

from src.extractor import DEFAULT_MODEL, extract_document

EVAL_FILE = Path(__file__).resolve().parent / "week-01-cases.jsonl"


def load_cases(path: Path = EVAL_FILE) -> list[dict]:
    cases = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                cases.append(json.loads(line))
    return cases


def run_eval(model: str = DEFAULT_MODEL) -> None:
    cases = load_cases()
    passed = 0

    print(f"Running {len(cases)} eval cases on model='{model}'...\n")

    for case in cases:
        case_id = case["id"]
        try:
            doc = extract_document(case["text"], model=model)
            type_ok = doc.doc_type == case["expected_doc_type"]

            combined_text = (doc.summary + " " + " ".join(doc.key_points)).lower()
            missing_terms = [
                term for term in case["must_contain_terms"] if term.lower() not in combined_text
            ]
            terms_ok = len(missing_terms) == 0

            if type_ok and terms_ok:
                passed += 1
                print(f"[PASS] {case_id}: doc_type={doc.doc_type} (conf={doc.confidence:.2f})")
            else:
                print(
                    f"[FAIL] {case_id}: expected={case['expected_doc_type']}, got={doc.doc_type}, "
                    f"missing_terms={missing_terms}"
                )
        except Exception as exc:
            print(f"[ERROR] {case_id}: {type(exc).__name__}: {exc}")

    print(f"\nScore: {passed}/{len(cases)} ({passed / len(cases):.0%})")


if __name__ == "__main__":
    run_eval()