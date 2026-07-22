"""Semantic retrieval over contract chunks (embedding-based clause search)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ChunkHit:
    text: str
    score: float
    start: int
    end: int


class SemanticIndex:
    """In-memory chunk index using sentence-transformers cosine similarity."""

    def __init__(self, model_name: str, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device=device)
        self.chunks: list[str] = []
        self.spans: list[tuple[int, int]] = []
        self.embeddings: np.ndarray | None = None

    def build(self, text: str, chunk_size: int = 500, overlap: int = 50) -> int:
        self.chunks = []
        self.spans = []
        if not text.strip():
            self.embeddings = np.zeros((0, 1))
            return 0

        i = 0
        n = len(text)
        while i < n:
            end = min(i + chunk_size, n)
            chunk = text[i:end].strip()
            if chunk:
                self.chunks.append(chunk)
                self.spans.append((i, end))
            if end >= n:
                break
            i = end - overlap

        self.embeddings = self.model.encode(
            self.chunks, normalize_embeddings=True, show_progress_bar=False
        )
        return len(self.chunks)

    def search(self, query: str, top_k: int = 5) -> list[ChunkHit]:
        if not self.chunks or self.embeddings is None or len(self.chunks) == 0:
            return []
        q = self.model.encode([query], normalize_embeddings=True, show_progress_bar=False)[
            0
        ]
        scores = self.embeddings @ q
        idx = np.argsort(-scores)[:top_k]
        hits: list[ChunkHit] = []
        for i in idx:
            start, end = self.spans[int(i)]
            hits.append(
                ChunkHit(
                    text=self.chunks[int(i)],
                    score=float(scores[int(i)]),
                    start=start,
                    end=end,
                )
            )
        return hits
