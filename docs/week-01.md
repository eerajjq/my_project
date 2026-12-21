# Week 1 Summary: Structured Extraction, PDFs & Evals Baseline

## 1. Setup & How to Run

- **Dependencies:** `requirements.txt` (`openai`, `pydantic`, `python-dotenv`, `pypdf`, `pytest`).
- **Config:** `.env` at the project root containing `OPENAI_API_KEY`.
- **CLI precedence (`evals/run_eval.py`):** `--eval-file` > `--pdf` (file or directory) > default `evals/week-01-cases.jsonl`.
- **Run evals with telemetry:** `python -m evals.run_eval --out evals/results/week01-baseline.jsonl`
- **Classify PDFs:** `python -m evals.run_eval --pdf data/pdfs/ [--recursive] [--max-pages N]`

## 2. Architectural Decisions

- **One-way module boundaries:**
  - `src/pdfhelper.py`: Low-level `pypdf` text extraction (`extract_text_from_pdf`). No imports from `extractor.py`.
  - `src/extractor.py`: Hardened `ExtractedDocument` schema, `TAXONOMY_RULES`, `extract_document_with_telemetry()`, single-PDF helper, and `classify_pdf_dir()`.
  - `evals/run_eval.py`: CLI harness reporting `schema_ok`, `type_ok`, `terms_ok`, and `errors` independently, with optional JSONL output.
- **Schema vs. policy separation:** `ExtractedDocument` enforces structural contracts (`extra="forbid"`, non-blank stripped strings, `Literal["invoice", "memo", "report", "other"]`, `confidence` in `[0.0, 1.0]`). Classification boundaries live in `TAXONOMY_RULES` in the system prompt, not inside Pydantic descriptions.
- **Client reuse & fault tolerance:** `classify_pdf_dir()` reuses one `OpenAI` client across files and records per-file errors without aborting the batch.
- **Data hygiene:** Local/scratch PDFs live under gitignored `data/pdfs/`.

## 3. Evaluation Results (Model: `gpt-4o-mini`)

### Text Eval Suite (9 Cases, including Adversarial & Audience Variations)

| Run | Schema | Type Accuracy | Must-Contain Terms | Errors | Notes |
| --- | --- | --- | --- | --- | --- |
| Baseline (pre-audience rule) | 9/9 (100%) | 6/9 (67%) | 9/9 (100%) | 0 | `oth-01`, `memo-maint-negated`, and `oth-maint-public` misclassified at `conf=0.90` |
| Taxonomy v1 (audience + anti-negation rules) | 9/9 (100%) | 7/9 (78%) | 9/9 (100%) | 0 | `oth-maint-public` fixed; `oth-01` and `memo-maint-negated` failed at `conf=0.90` |
| Taxonomy v1 re-run (same prompt) | 9/9 (100%) | 8/9 (89%) | 9/9 (100%) | 0 | `memo-maint-negated` flipped to `memo`; `oth-01` still `memo` at `conf=0.90` |
| Taxonomy v1 + independence instruction (Trial A) | 9/9 (100%) | 9/9 (100%) | 9/9 (100%) | 0 | All pass in one run |
| Taxonomy v1 + independence instruction (Trial B) | 9/9 (100%) | 7/9 (78%) | 9/9 (100%) | 0 | Exact same prompt reverted to 2 fails on borderline cases |

### Real PDF Smoke Tests (`data/pdfs/`)

- **Before `TAXONOMY_RULES`:** Capital One Shopping hotel listings, Morningstar Q4 2026 Markets Observer, and Risch testimony all returned `doc_type=report` at `conf=0.95`.
- **After `TAXONOMY_RULES`:**
  - `London, United Kingdom Hotels ... .pdf` -> `other` (`conf=0.90`)
  - `Markets_Observer_26Q4_Final.pdf` -> `report` (`conf=0.95`)
  - `Testimony-Risch-2020-11-19.pdf` -> `other` (`conf=0.90`)
  - `sample.pdf` (3-page *Lorem ipsum* test PDF) -> `other` (`conf=0.90`)

## 4. Known Limitations

- **Single-run non-determinism:** Identical prompts swung between 7/9 and 9/9 on `memo` / `other` boundary cases.
- **Overconfident self-reported scores:** `gpt-4o-mini` consistently emitted `0.90`–`0.95` even on misclassified cases.
- **Stateless prompt caveat:** Each `responses.parse` call is already stateless, so cross-run "do not anchor" wording does not prevent sampling variance.
- **Keyword checks ≠ factual accuracy:** `must_contain_terms` checks substring presence, not full semantic faithfulness.
- **PDF extraction scope:** `pypdf` extracts embedded text only; scanned/image-only PDFs require OCR.

## 5. What We Learned

1. **Schema compliance ≠ semantic accuracy.** Valid Pydantic JSON can still carry a wrong label at `0.95` confidence.
2. **Treat LLM `confidence` as a self-reported signal**, not a calibrated probability or standalone release gate.
3. **Measure prompt edits with multi-trial evals** (`N>=3`) before claiming a fix.
4. **Separate untrusted input from system policy.** Wrapping `<document>...</document>` and keeping `TAXONOMY_RULES` in the system role held up against the prompt-injection case.