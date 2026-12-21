# Document Classification & Eval Pipeline

An evals-first Python pipeline that extracts structured metadata from raw text and PDFs using OpenAI Structured Outputs (`responses.parse` + Pydantic), separating **structural validity** (`schema_ok`) from **semantic accuracy** (`type_ok`, `terms_ok`) and **runtime errors**.

## Project Layout

```text
my_project/
├── .env                           # Local API key (gitignored)
├── .gitignore                     # Excludes secrets and local artifacts
├── .venv/                         # Local virtual environment (gitignored)
├── requirements.txt               # Python dependencies
├── README.md                      # Setup instructions and CLI commands
├── data/
│   └── pdfs/                      # Local/scratch PDFs (can be gitignored if needed)
├── docs/
│   └── week-01.md                 # Architecture, baseline results & lessons learned
├── evals/
│   ├── run_eval.py                # CLI harness for JSONL evals & PDF classification
│   ├── week-01-cases.jsonl         # Labeled eval dataset (standard + adversarial cases)
│   └── results/
│       └── week01-baseline.jsonl   # Logged run artifacts (tokens, latency, metrics)
└── src/
    ├── pdfhelper.py               # Low-level pypdf text extraction
    └── extractor.py               # Schema, TAXONOMY_RULES, telemetry & batch helpers
```


## Setup (Windows PowerShell)

Run the following commands from the project root.

### 1. Create and activate the virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure the OpenAI API key

Create a `.env` file in the project root:

```text
OPENAI_API_KEY=sk-...
```

Never commit your `.env` file or API key to Git.

## Run Commands

### Run the default evaluation dataset

```powershell
python -m evals.run_eval
```

### Run a specific evaluation dataset

```powershell
python -m evals.run_eval --eval-file evals/week-01-cases.jsonl
```

### Run evaluations and save results

```powershell
python -m evals.run_eval --out evals/results/week01-baseline.jsonl
```

### Classify a single PDF

```powershell
python -m evals.run_eval --pdf data/pdfs/sample.pdf --max-pages 3
```

### Classify PDFs recursively

```powershell
python -m evals.run_eval --pdf data/pdfs/ --recursive
```

### Run unit tests

```powershell
pytest
```

**CLI precedence:** `--eval-file` > `--pdf` > default evaluation dataset.

## Documentation

See [Week 01](docs/week-01.md) for:

- Architecture and design decisions
- Baseline vs. taxonomy-v1 evaluation results
- Non-determinism findings
- Lessons learned and limitations
