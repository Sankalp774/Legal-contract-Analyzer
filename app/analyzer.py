"""
Legal Contract Analyzer — core NLP helpers.

Pipeline:
  document → text extraction → summarization → regex clause extract → QG → answer eval
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import docx
import fitz  # PyMuPDF
from pptx import Presentation


def extract_text(file_path: str | Path) -> str:
    """Extract plain text from PDF, DOCX, or PPTX."""
    path = Path(file_path)
    suffix = path.suffix.lower()
    text = ""

    if suffix == ".pdf":
        with fitz.open(path) as doc:
            for page in doc:
                text += page.get_text()
    elif suffix == ".docx":
        document = docx.Document(path)
        text = "\n".join(p.text for p in document.paragraphs)
    elif suffix == ".pptx":
        prs = Presentation(path)
        for slide in prs.slides:
            for shape in slide.shapes:
                if hasattr(shape, "text"):
                    text += shape.text + "\n"
    else:
        raise ValueError(f"Unsupported format: {suffix}. Use .pdf, .docx, or .pptx.")

    return text.strip()


def extract_clauses(text: str) -> dict[str, list[str]]:
    """Heuristic regex extraction of common contract fields (not legal advice)."""
    return {
        "Parties": re.findall(
            r"(?:between|among)\s+([^.,;\n]+)", text, re.IGNORECASE
        ),
        "Term": re.findall(
            r"(?:Term(?:ination)?(?:\s+Clause)?)[\s\S]{0,200}?\d{1,2}[-/]\d{1,2}[-/]\d{2,4}",
            text,
            re.IGNORECASE,
        ),
        "Payment": re.findall(
            r"(?:Payment|Compensation)[\s\S]{0,200}?(?:\$\s?\d[\d,.]*)",
            text,
            re.IGNORECASE,
        ),
        "Obligations": re.findall(
            r"(?:Obligations|Duties)[\s\S]{0,200}", text, re.IGNORECASE
        ),
    }


def format_clauses(clauses: dict[str, list[str]], max_items: int = 3) -> str:
    lines: list[str] = []
    for name, items in clauses.items():
        lines.append(f"### {name}")
        if not items:
            lines.append("- (none matched by heuristics)")
            continue
        for item in items[:max_items]:
            snippet = item.strip().replace("\n", " ")
            if len(snippet) > 160:
                snippet = snippet[:160] + "..."
            lines.append(f"- {snippet}")
        lines.append("")
    return "\n".join(lines).strip()


def summarize_legal_text(summarizer: Any, text: str, max_chunk: int = 1000) -> str:
    """Chunk long contracts and summarize each chunk with an HF summarization pipeline."""
    if not text.strip():
        return "No text extracted from document."

    chunks = [text[i : i + max_chunk] for i in range(0, len(text), max_chunk)]
    parts: list[str] = []
    for chunk in chunks[:8]:  # cap work for demos
        prompt = (
            "Summarize this legal contract excerpt, highlighting parties, "
            f"obligations, payment, and termination:\n\n{chunk}"
        )
        out = summarizer(prompt, max_length=150, min_length=40, do_sample=False)[0][
            "summary_text"
        ]
        parts.append(out)
    return "\n\n".join(parts).strip()


def generate_legal_questions(generator: Any, text: str, num_q: int = 3) -> str:
    snippet = text[:1200]
    prompt = (
        f"Generate {num_q} legal comprehension questions (with short answers) "
        f"based on this contract passage:\n\n{snippet}"
    )
    out = generator(prompt, max_length=512, do_sample=False)[0]
    # pipelines differ: summarization/text2text vs text-generation
    return (out.get("generated_text") or out.get("summary_text") or str(out)).strip()


def evaluate_answer(score_fn: Any, user_answer: str, correct_answer: str) -> str:
    """Semantic similarity feedback via BERTScore (F1 thresholds)."""
    if not user_answer.strip() or not correct_answer.strip():
        return "Provide both your answer and a reference answer."

    _p, _r, f1 = score_fn(
        [user_answer],
        [correct_answer],
        lang="en",
        model_type="bert-base-uncased",
    )
    value = float(f1.item())
    if value > 0.9:
        return f"Correct (BERTScore F1={value:.3f})"
    if value > 0.6:
        return f"Partially correct (BERTScore F1={value:.3f})"
    return f"Incorrect (BERTScore F1={value:.3f})"
