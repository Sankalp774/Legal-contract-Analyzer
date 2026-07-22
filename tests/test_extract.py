from pathlib import Path

from app.analyzer import extract_clauses, extract_text, format_clauses

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples" / "sample_nda.txt"


def test_extract_text_txt():
    text = extract_text(SAMPLE)
    assert "NON-DISCLOSURE" in text
    assert "Acme Research" in text


def test_clause_heuristics_find_parties_and_payment():
    text = extract_text(SAMPLE)
    clauses = extract_clauses(text)
    assert clauses["Parties"]
    assert clauses["Payment"]
    md = format_clauses(clauses)
    assert "Parties" in md
