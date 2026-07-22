# Legal Contract Analyzer

Educational **NLP tool** that turns a contract PDF/DOCX/PPTX into:

1. Extracted plain text  
2. An AI **summary** (BART)  
3. **Heuristic clause highlights** (regex: parties, term, payment, obligations)  
4. **Study questions** (FLAN-T5)  
5. Optional **answer evaluation** (BERTScore)

> **Not legal advice.** Demo / learning project for applied NLP.

## Screenshots

Screenshots from the Gradio UI live in [`docs/screenshots/`](docs/screenshots/).

## Tech stack

| Layer | Choice |
|-------|--------|
| UI | Gradio |
| Summarization | `facebook/bart-large-cnn` |
| Question generation | `google/flan-t5-base` |
| Answer scoring | BERTScore (`bert-base-uncased`) |
| Parsing | PyMuPDF, python-docx, python-pptx |

## Project layout

```text
app/
  main.py          # Gradio entrypoint
  analyzer.py      # Extraction, summary, clauses, QG, eval
scripts/
  preprocess_data.py
docs/screenshots/
archive/           # Original Colab cell history (reference only)
requirements.txt
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

First run downloads Hugging Face model weights (needs network + disk).

## Run

```bash
python -m app.main
# or
python app/main.py
```

Open the local Gradio URL, upload a sample contract, click **Analyze document**.

## What I built (for recruiters)

- End-to-end **document → NLP → UI** pipeline for a legaltech-style workflow  
- Chunked summarization for long contracts  
- Lightweight clause heuristics + generative Q&A for learning  
- Clean package structure (was previously scattered Colab cells)

## Limitations

- Clause extraction is **regex-based**, not a trained IE model  
- Models are general-purpose, not fine-tuned on contracts  
- Long PDFs are truncated for demo latency  
- No production auth, storage, or compliance features

## Archive

Original Google Colab experiments are preserved under `archive/` for history; the runnable app is under `app/`.

## License

MIT (if you add a LICENSE file) — educational use.
