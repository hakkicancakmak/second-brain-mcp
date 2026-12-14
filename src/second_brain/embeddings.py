"""Optional local ONNX embedding provider and Reciprocal Rank Fusion (RRF) helpers."""

from __future__ import annotations

import math
from typing import Iterable

from .models import Embedder, NullEmbedder

DEFAULT_LOCAL_MODEL = "BAAI/bge-small-en-v1.5"


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length dense vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for x, y in zip(a, b):
        dot += x * y
        norm_a += x * x
        norm_b += y * y
    denom = math.sqrt(norm_a) * math.sqrt(norm_b)
    return (dot / denom) if denom > 0.0 else 0.0


def reciprocal_rank_fusion(ranked_lists: Iterable[list[str]], k: int = 60) -> dict[str, float]:
    """Fuse multiple ranked ID lists into unified RRF scores."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, item_id in enumerate(ranked):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank + 1)
    return scores


class LocalOnnxEmbedder:
    """Optional zero-API-key local ONNX embedder backed by fastembed."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = (model_name or "").strip() or DEFAULT_LOCAL_MODEL
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from fastembed import TextEmbedding  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    'Local semantic search requires the optional semantic extra: '
                    'pip install "second-brain-mcp-server[semantic]"'
                ) from exc
            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_text(self, text: str) -> list[float]:
        """Return dense normalized embedding vector for text."""
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        model = self._load()
        vec = next(iter(model.embed([cleaned])), None)
        if vec is None:
            return []
        return [float(v) for v in vec]


def build_embedder(provider: str, model_name: str | None = None) -> Embedder:
    """Instantiate configured Embedder (`none` -> NullEmbedder, `local`/`fastembed` -> LocalOnnxEmbedder)."""
    prov = (provider or "none").strip().lower()
    if prov in ("", "none", "off", "disabled"):
        return NullEmbedder()
    if prov in ("local", "fastembed", "onnx"):
        return LocalOnnxEmbedder(model_name=model_name)
    raise ValueError(f"Unsupported embedding provider '{provider}'. Supported: none, local.")
