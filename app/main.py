"""
Gradio UI for Legal Contract Analyzer.

Run:
  python -m app.main
  # or: python app/main.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow `python app/main.py` from repo root
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
from transformers import pipeline

from app.analyzer import (
    evaluate_answer,
    extract_clauses,
    extract_text,
    format_clauses,
    generate_legal_questions,
    summarize_legal_text,
)

# Lazy-ish load at startup (first run downloads models)
print("Loading models (first run may download weights)...")
summarizer = pipeline("summarization", model="facebook/bart-large-cnn")
generator = pipeline("text2text-generation", model="google/flan-t5-base")
print("Models ready.")


def process_contract(file):
    if file is None:
        return "", "Upload a PDF, DOCX, or PPTX first.", "", ""

    path = file.name if hasattr(file, "name") else str(file)
    raw_text = extract_text(path)
    summary = summarize_legal_text(summarizer, raw_text)
    clauses = format_clauses(extract_clauses(raw_text))
    questions = generate_legal_questions(generator, raw_text)
    return raw_text[:12000], summary, clauses, questions


def answer_question(user_ans: str, correct_ans: str):
    try:
        from bert_score import score as bert_score
    except ImportError:
        return "Install bert-score to enable answer evaluation."

    return evaluate_answer(bert_score, user_ans, correct_ans)


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Legal Contract Analyzer") as demo:
        gr.Markdown(
            """
# Legal Contract Analyzer
Upload a contract → extract text → summarize → pull key clauses → generate study questions.

**Disclaimer:** Educational / demo tooling only — not legal advice.
"""
        )

        with gr.Row():
            file_input = gr.File(
                label="Upload legal document",
                file_types=[".pdf", ".docx", ".pptx"],
            )
            process_btn = gr.Button("Analyze document", variant="primary")

        raw_output = gr.Textbox(label="Extracted text (truncated)", lines=10)
        summary_output = gr.Textbox(label="Summary", lines=6)
        clause_output = gr.Textbox(label="Key clauses (heuristic)", lines=8)
        question_output = gr.Textbox(label="Generated questions", lines=6)

        process_btn.click(
            fn=process_contract,
            inputs=file_input,
            outputs=[raw_output, summary_output, clause_output, question_output],
        )

        gr.Markdown("## Answer evaluation (optional)")
        user_ans = gr.Textbox(label="Your answer")
        correct_ans = gr.Textbox(label="Reference answer")
        feedback = gr.Textbox(label="Feedback")
        eval_btn = gr.Button("Evaluate answer")
        eval_btn.click(
            fn=answer_question,
            inputs=[user_ans, correct_ans],
            outputs=feedback,
        )

    return demo


if __name__ == "__main__":
    build_ui().launch()
