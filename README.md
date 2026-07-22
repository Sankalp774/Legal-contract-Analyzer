# Legal Contract Analyzer

**Applied NLP system** for educational contract analysis:

```text
PDF/DOCX/PPTX/TXT
    → extraction
    → BART summarization (chunked)
    → multi-field heuristic IE (parties, payment, liability, …)
    → MiniLM semantic retrieval over chunks
    → FLAN-T5 study questions
    → optional BERTScore answer scoring
```

> **Not legal advice.** Research / portfolio demo with measurable pipeline stages.

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](#)
[![Stack](https://img.shields.io/badge/stack-transformers%20%7C%20sentence--transformers%20%7C%20gradio-green)](#)

## Why this is interview-grade

| Signal recruiters look for | Where it is |
|----------------------------|-------------|
| End-to-end NLP product | `app/pipeline.py` + Gradio UI |
| Hybrid retrieval (rules + embeddings) | `app/analyzer.py` + `app/semantic.py` |
| Latency instrumentation | JSON meta panel / CLI dump |
| Offline eval harness | `eval/run_eval.py` → `metrics/eval_report.json` |
| Tests + Docker | `tests/`, `Dockerfile` |
| Honest limitations | below |

## Architecture

```text
┌────────────┐   ┌─────────────┐   ┌──────────────────┐
│  extract   │──▶│  summarize  │──▶│ heuristic clauses │
└────────────┘   └─────────────┘   └────────┬─────────┘
                                            │
┌────────────┐   ┌─────────────┐            │
│   QG       │◀──┤  semantic   │◀───────────┘
│ (FLAN-T5)  │   │  MiniLM     │
└────────────┘   └─────────────┘
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# UI
python -m app.main

# CLI JSON
python -m app.main --cli samples/sample_nda.txt

# Unit tests (no heavy models)
pytest tests/ -q

# Eval (downloads MiniLM once)
python -m eval.run_eval
```

### Docker

```bash
docker build -t legal-analyzer .
docker run --rm -p 7860:7860 legal-analyzer
```

## Models (configurable via env)

| Role | Default | Env |
|------|---------|-----|
| Summarization | `facebook/bart-large-cnn` | `SUMMARIZER_MODEL` |
| Question gen | `google/flan-t5-base` | `QG_MODEL` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | `EMBED_MODEL` |

## Sample metrics (run `eval` to regenerate)

On the included synthetic NDA, the harness reports:

- **Clause-field recall** across 7 gold fields (heuristic hit rate)
- Whether **liability** content ranks in semantic top-k

See `metrics/eval_report.json` after running eval.

## Project layout

```text
app/           # product code (config, pipeline, semantic, UI)
samples/       # synthetic NDA for demos + eval
eval/          # offline evaluation
tests/         # unit tests (extraction/clauses)
metrics/       # generated reports
archive/       # original Colab history
docs/screenshots/
```

## Limitations

- Heuristic IE ≠ trained NER/IE on CUAD-scale data  
- Generative models are general-domain, not legal-finetuned  
- Long PDFs are chunk-capped for latency  
- No production auth, audit, or compliance certifications  

## Author

Sankalp Sahu — Applied AI / NLP portfolio project.
