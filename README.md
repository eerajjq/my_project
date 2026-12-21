# Document Classification & Eval Pipeline

An evals-first Python pipeline that extracts structured metadata from raw text and PDFs using OpenAI Structured Outputs (`responses.parse` + Pydantic), separating **structural validity** (`schema_ok`) from **semantic accuracy** (`type_ok`, `terms_ok`) and **runtime errors**.

## Project Layout

```text
my_project/
├── .env                        # Local API key (gitignored)
├── requirements.txt            # Python dependencies
├── README.md                   # Setup & CLI commands
├── data/
│   └── pdfs/                   # Local/scratch PDFs (gitignored)
├── docs/
│   └── week-01.md              # Architecture, baseline results & lessons learned
├── evals/
│   ├── run_eval.py             # CLI harness for JSONL evals & PDF classification
│   ├── week-01-cases.jsonl     # Labeled eval dataset (standard + adversarial cases)
│   └── results/
│       └── week01-baseline.jsonl  # Logged run artifacts (tokens, latency, metrics)
└── src/
    ├── pdfhelper.py            # Low-level pypdf text extraction
    └── extractor.py            # Schema, TAXONOMY_RULES, telemetry & batch helpers