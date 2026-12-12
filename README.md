# Legal Contract Analyzer

![Legal-contract-Analyzer project poster](docs/artwork/project-poster.png)

> **Created:** (2025-04-01)  
> **Latest update:** (2026-07-22) — Hybrid NLP pipeline + MiniLM semantic retrieval + Gradio app package

## About

Educational **NLP pipeline** for contracts:

```text
PDF/DOCX/PPTX/TXT → extract → BART summary → clause heuristics
                 → MiniLM semantic search → FLAN-T5 questions → BERTScore eval
```

> **Not legal advice.**

## What I learned

| Topic | How this project taught it |
|-------|----------------------------|
| Document ingestion | PyMuPDF, python-docx, pptx |
| Generative NLP | BART summarization, FLAN-T5 QG |
| Hybrid IE | Regex clause fields + embeddings |
| Semantic search | sentence-transformers chunk retrieval |
| Evaluation | Field recall harness, latency timing |
| Shipping NLP | Gradio UI, Docker, pytest |

## Quickstart

```bash
pip install -r requirements.txt
python -m app.main
python -m app.main --cli samples/sample_nda.txt
pytest tests/ -q
python -m eval.run_eval
```

## Author

Sankalp Sahu — Applied AI / NLP
