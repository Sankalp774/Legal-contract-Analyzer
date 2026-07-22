"""
Gradio UI + optional CLI for Legal Contract Analyzer.

  python -m app.main
  python -m app.main --cli path/to/contract.txt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr

from app.analyzer import evaluate_answer
from app.pipeline import ContractPipeline

PIPELINE = ContractPipeline()


def process_contract(file, semantic_query: str):
    if file is None:
        return "", "Upload a document first.", "", "", "[]", "{}"
    path = file.name if hasattr(file, "name") else str(file)
    result = PIPELINE.analyze(path, semantic_query=semantic_query or "liability termination payment")
    hits_md = "\n\n".join(
        f"**score={h['score']}**\n{h['text']}" for h in result.semantic_hits
    ) or "(no hits)"
    return (
        result.raw_text,
        result.summary,
        result.clauses_markdown,
        result.questions,
        hits_md,
        json.dumps({"latency_ms": result.latency_ms, "models": result.models}, indent=2),
    )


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
# Legal Contract Analyzer — Applied NLP
**Extract → Summarize → Heuristic clauses → Semantic retrieval → Study QG**

Educational / research demo — **not legal advice**.
"""
        )
        with gr.Row():
            file_input = gr.File(
                label="Contract (.pdf / .docx / .pptx / .txt)",
                file_types=[".pdf", ".docx", ".pptx", ".txt"],
            )
            semantic_query = gr.Textbox(
                label="Semantic search query",
                value="termination liability confidentiality payment obligations",
            )
        process_btn = gr.Button("Analyze", variant="primary")

        raw_output = gr.Textbox(label="Extracted text (truncated)", lines=8)
        summary_output = gr.Textbox(label="Summary", lines=6)
        clause_output = gr.Textbox(label="Heuristic clauses", lines=8)
        question_output = gr.Textbox(label="Generated questions", lines=5)
        semantic_output = gr.Textbox(label="Semantic top chunks", lines=8)
        meta_output = gr.Code(label="Latency + models (JSON)", language="json")

        process_btn.click(
            fn=process_contract,
            inputs=[file_input, semantic_query],
            outputs=[
                raw_output,
                summary_output,
                clause_output,
                question_output,
                semantic_output,
                meta_output,
            ],
        )

        gr.Markdown("## Answer evaluation (BERTScore)")
        user_ans = gr.Textbox(label="Your answer")
        correct_ans = gr.Textbox(label="Reference answer")
        feedback = gr.Textbox(label="Feedback")
        gr.Button("Evaluate").click(
            fn=answer_question, inputs=[user_ans, correct_ans], outputs=feedback
        )
    return demo


def cli_analyze(path: str, query: str) -> None:
    result = PIPELINE.analyze(path, semantic_query=query)
    print(json.dumps(result.to_dict(), indent=2)[:8000])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", type=str, help="Analyze a file and print JSON")
    parser.add_argument(
        "--query",
        type=str,
        default="termination liability payment confidentiality",
    )
    args = parser.parse_args()
    if args.cli:
        cli_analyze(args.cli, args.query)
    else:
        build_ui().launch()
