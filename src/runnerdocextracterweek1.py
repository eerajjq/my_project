from __future__ import annotations

from src.extractor import extract_document


def main() -> None:
    sample_text = (
        "Memo: Engineering will complete API migration by Friday. "
        "All endpoints require integration tests before deployment."
    )
    result = extract_document(sample_text)
    print(result.model_dump_json(indent=2))


if __name__ == "__main__":
    main()