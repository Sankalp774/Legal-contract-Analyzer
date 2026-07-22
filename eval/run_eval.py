"""
Offline evaluation harness (no GPU required for heuristic checks).

Measures:
- clause-field hit rate on sample_nda.txt (regex gold)
- semantic retrieval ranks target keywords in top-k

Usage:
  python -m eval.run_eval
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.analyzer import extract_clauses, extract_text
from app.semantic import SemanticIndex
from app.config import settings


def main() -> None:
    sample = ROOT / "samples" / "sample_nda.txt"
    text = extract_text(sample)
    clauses = extract_clauses(text)

    gold_fields = [
        "Parties",
        "Payment",
        "Term",
        "Confidentiality",
        "Liability",
        "Governing Law",
        "Obligations",
    ]
    hits = sum(1 for f in gold_fields if clauses.get(f))
    field_recall = hits / len(gold_fields)

    index = SemanticIndex(settings.embed_model, device="cpu")
    index.build(text, chunk_size=400, overlap=50)
    results = index.search("limitation of liability indemnification", top_k=3)
    top_text = " ".join(h.text.lower() for h in results)
    semantic_ok = "liability" in top_text or "indemnif" in top_text

    report = {
        "sample": str(sample.name),
        "clause_field_recall": round(field_recall, 3),
        "fields_hit": {f: bool(clauses.get(f)) for f in gold_fields},
        "semantic_liability_in_topk": semantic_ok,
        "semantic_top_scores": [round(h.score, 4) for h in results],
        "embed_model": settings.embed_model,
        "notes": "Heuristic + retrieval eval on synthetic NDA; not a legal benchmark.",
    }

    out = ROOT / "metrics" / "eval_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
