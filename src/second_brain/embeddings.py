"""Pluggable embedding providers (Local ONNX, Gemini Paid Tier 1, Ollama) and RRF fusion helpers."""

from __future__ import annotations

import base64
import json
import math
import os
import urllib.error
import urllib.request
from collections import OrderedDict
from typing import Iterable

from .models import Embedder, NullEmbedder

DEFAULT_LOCAL_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_GEMINI_MODEL = "gemini-embedding-001"
DEFAULT_GEMINI_MULTIMODAL_MODEL = "gemini-embedding-2"
DEFAULT_OLLAMA_EMBED_MODEL = "nomic-embed-text"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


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


def reciprocal_rank_fusion(
    ranked_lists: Iterable[list[str]],
    k: int = 60,
    weights: list[float] | None = None,
) -> dict[str, float]:
    """Fuse multiple ranked ID lists into unified weighted RRF scores."""
    scores: dict[str, float] = {}
    for list_idx, ranked in enumerate(ranked_lists):
        w = weights[list_idx] if (weights is not None and list_idx < len(weights)) else 1.0
        for rank, item_id in enumerate(ranked):
            scores[item_id] = scores.get(item_id, 0.0) + w / (k + rank + 1)
    return scores


class LocalOnnxEmbedder:
    """Optional zero-API-key local ONNX embedder backed by fastembed."""

    is_cloud: bool = False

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

    def embed_query(self, text: str) -> list[float]:
        return self.embed_text(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        return [[float(v) for v in vec] for vec in model.embed(texts)]


class GeminiEmbedder:
    """Multilingual + multimodal Gemini embedding provider using GEMINI_API_KEY (Paid Tier 1).

    Uses `gemini-embedding-001` (or `gemini-embedding-2` for multimodal text+image)
    with Matryoshka dimensionality reduction (default 768) and an in-memory query cache.
    Strictly skips `allow_cloud=False` and `visibility='private'` records in MemoryIndex.
    """

    is_cloud: bool = True

    def __init__(
        self,
        api_key: str,
        model_name: str | None = None,
        output_dimensionality: int = 768,
        cache_size: int = 256,
    ) -> None:
        self._api_key = api_key.strip()
        if not self._api_key:
            raise ValueError("GEMINI_API_KEY is required when BRAIN_EMBEDDING_PROVIDER=gemini.")
        raw_model = (model_name or "").strip() or DEFAULT_GEMINI_MODEL
        self.model_name = raw_model.removeprefix("models/")
        self.output_dimensionality = max(128, min(int(output_dimensionality), 3072))
        self._query_cache: OrderedDict[str, list[float]] = OrderedDict()
        self._cache_size = cache_size

    def _post(self, endpoint: str, payload: dict) -> dict:
        url = f"{GEMINI_API_BASE}/{endpoint}"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self._api_key,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=30.0) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Gemini embedding HTTP {exc.code}: {body}") from exc

    def _embed_single(self, text: str, task_type: str) -> list[float]:
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        payload = {
            "model": f"models/{self.model_name}",
            "content": {"parts": [{"text": cleaned[:8000]}]},
            "taskType": task_type,
            "outputDimensionality": self.output_dimensionality,
        }
        resp = self._post(f"models/{self.model_name}:embedContent", payload)
        values = (resp.get("embedding") or {}).get("values") or []
        return [float(v) for v in values]

    def embed_text(self, text: str) -> list[float]:
        """Embed a memory document for storage (`RETRIEVAL_DOCUMENT`)."""
        return self._embed_single(text, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query (`RETRIEVAL_QUERY`) with in-memory LRU caching."""
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        if cleaned in self._query_cache:
            self._query_cache.move_to_end(cleaned)
            return self._query_cache[cleaned]
        vec = self._embed_single(cleaned, "RETRIEVAL_QUERY")
        if vec:
            self._query_cache[cleaned] = vec
            if len(self._query_cache) > self._cache_size:
                self._query_cache.popitem(last=False)
        return vec

    def embed_batch(self, texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
        """Batch-embed up to 100 documents per HTTP call via :batchEmbedContents."""
        if not texts:
            return []
        results: list[list[float]] = []
        chunk_size = 80
        for start in range(0, len(texts), chunk_size):
            chunk = texts[start : start + chunk_size]
            reqs = [
                {
                    "model": f"models/{self.model_name}",
                    "content": {"parts": [{"text": (t or "").strip()[:8000] or " "}]},
                    "taskType": task_type,
                    "outputDimensionality": self.output_dimensionality,
                }
                for t in chunk
            ]
            resp = self._post(f"models/{self.model_name}:batchEmbedContents", {"requests": reqs})
            for emb in resp.get("embeddings") or []:
                vals = emb.get("values") or []
                results.append([float(v) for v in vals])
        return results

    def embed_multimodal(self, text: str, mime_type: str, data_bytes: bytes) -> list[float]:
        """Embed text + binary image/PDF using `gemini-embedding-2`."""
        mm_model = (
            self.model_name
            if "embedding-2" in self.model_name
            else DEFAULT_GEMINI_MULTIMODAL_MODEL
        )
        parts: list[dict] = []
        if text.strip():
            parts.append({"text": text.strip()[:4000]})
        parts.append(
            {
                "inlineData": {
                    "mimeType": mime_type,
                    "data": base64.b64encode(data_bytes).decode("ascii"),
                }
            }
        )
        payload = {
            "model": f"models/{mm_model}",
            "content": {"parts": parts},
            "outputDimensionality": self.output_dimensionality,
        }
        resp = self._post(f"models/{mm_model}:embedContent", payload)
        values = (resp.get("embedding") or {}).get("values") or []
        return [float(v) for v in values]


class OllamaEmbedder:
    """100% local Ollama embedder for zero-cloud semantic search."""

    is_cloud: bool = False

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str = "http://127.0.0.1:11434",
    ) -> None:
        self.model_name = (model_name or "").strip() or DEFAULT_OLLAMA_EMBED_MODEL
        self.base_url = base_url.rstrip("/")

    def embed_text(self, text: str) -> list[float]:
        cleaned = (text or "").strip()
        if not cleaned:
            return []
        payload = {"model": self.model_name, "input": cleaned[:8000]}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/embed",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        embs = body.get("embeddings") or []
        if embs and isinstance(embs[0], list):
            return [float(v) for v in embs[0]]
        return []

    def embed_query(self, text: str) -> list[float]:
        return self.embed_text(text)


def build_embedder(
    provider: str,
    model_name: str | None = None,
    *,
    api_key: str = "",
    output_dimensionality: int = 768,
    ollama_base_url: str = "http://127.0.0.1:11434",
) -> Embedder:
    """Instantiate configured Embedder (`none`, `local`, `gemini`, `ollama`)."""
    prov = (provider or "none").strip().lower()
    if prov in ("", "none", "off", "disabled"):
        return NullEmbedder()
    if prov in ("local", "fastembed", "onnx"):
        return LocalOnnxEmbedder(model_name=model_name)
    if prov == "gemini":
        key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not key:
            return NullEmbedder()
        return GeminiEmbedder(
            api_key=key,
            model_name=model_name,
            output_dimensionality=output_dimensionality,
        )
    if prov == "ollama":
        return OllamaEmbedder(model_name=model_name, base_url=ollama_base_url)
    raise ValueError(
        f"Unsupported embedding provider '{provider}'. Supported: none, local, gemini, ollama."
    )
