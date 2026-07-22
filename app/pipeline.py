"""End-to-end legal document analysis pipeline."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any

from app.analyzer import (
    extract_clauses,
    extract_text,
    format_clauses,
    generate_legal_questions,
    summarize_legal_text,
)
from app.config import settings
from app.semantic import SemanticIndex


@dataclass
class AnalysisResult:
    raw_text: str
    summary: str
    clauses_markdown: str
    questions: str
    semantic_hits: list[dict[str, Any]] = field(default_factory=list)
    latency_ms: dict[str, float] = field(default_factory=dict)
    models: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ContractPipeline:
    """Lazy-loads HF models once; reusable across requests."""

    def __init__(self) -> None:
        self._summarizer = None
        self._generator = None
        self._index: SemanticIndex | None = None

    def _ensure_models(self) -> None:
        if self._summarizer is None:
            from transformers import pipeline

            self._summarizer = pipeline(
                "summarization", model=settings.summarizer_model
            )
            self._generator = pipeline(
                "text2text-generation", model=settings.qg_model
            )
            self._index = SemanticIndex(settings.embed_model, device=settings.device)

    def analyze(
        self,
        file_path: str,
        semantic_query: str = "termination liability payment confidentiality obligations",
    ) -> AnalysisResult:
        self._ensure_models()
        assert self._summarizer and self._generator and self._index

        t0 = time.perf_counter()
        raw = extract_text(file_path)
        t_extract = time.perf_counter()

        summary = summarize_legal_text(
            self._summarizer,
            raw,
            max_chunk=settings.chunk_size,
        )
        # respect max chunks already inside summarize via slice; keep timing
        t_sum = time.perf_counter()

        clauses_md = format_clauses(extract_clauses(raw))
        t_clause = time.perf_counter()

        questions = generate_legal_questions(self._generator, raw)
        t_qg = time.perf_counter()

        self._index.build(raw, chunk_size=500, overlap=80)
        hits = self._index.search(semantic_query, top_k=settings.top_k_semantic)
        t_sem = time.perf_counter()

        return AnalysisResult(
            raw_text=raw[:15000],
            summary=summary,
            clauses_markdown=clauses_md,
            questions=questions,
            semantic_hits=[
                {"score": round(h.score, 4), "text": h.text[:400], "span": [h.start, h.end]}
                for h in hits
            ],
            latency_ms={
                "extract": round((t_extract - t0) * 1000, 1),
                "summarize": round((t_sum - t_extract) * 1000, 1),
                "clauses": round((t_clause - t_sum) * 1000, 1),
                "questions": round((t_qg - t_clause) * 1000, 1),
                "semantic": round((t_sem - t_qg) * 1000, 1),
                "total": round((t_sem - t0) * 1000, 1),
            },
            models={
                "summarizer": settings.summarizer_model,
                "qg": settings.qg_model,
                "embed": settings.embed_model,
            },
        )
