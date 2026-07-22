"""Runtime configuration for Legal Contract Analyzer."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    summarizer_model: str = os.getenv("SUMMARIZER_MODEL", "facebook/bart-large-cnn")
    qg_model: str = os.getenv("QG_MODEL", "google/flan-t5-base")
    embed_model: str = os.getenv(
        "EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    max_summary_chunks: int = int(os.getenv("MAX_SUMMARY_CHUNKS", "8"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    top_k_semantic: int = int(os.getenv("TOP_K_SEMANTIC", "5"))
    device: str = os.getenv("DEVICE", "cpu")


settings = Settings()
