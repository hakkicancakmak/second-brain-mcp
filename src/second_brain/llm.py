"""Thin, zero-dependency LLM adapter (Gemini Paid Tier 1, Ollama, or Null) + Push webhook helper.

Follows strict privacy boundaries: callers must check `is_cloud` and filter out
`visibility == 'private'` and `allow_cloud == False` records before calling cloud providers.
"""

from __future__ import annotations

import base64
import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from .config import Settings

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"


def _strip_json_fences(raw: str) -> str:
    text = (raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    headers: dict[str, str] | None = None,
    method: str | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    req_headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if headers:
        req_headers.update(headers)
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req_method = method or ("POST" if data is not None else "GET")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=req_method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} calling LLM endpoint: {body}") from exc


class LLMClient(Protocol):
    """Minimal provider-agnostic LLM interface (fast/smart profiles)."""

    provider: str
    is_cloud: bool

    def available(self) -> bool: ...

    def generate_text(
        self,
        prompt: str,
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> str: ...

    def generate_json(
        self,
        prompt: str,
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 4096,
    ) -> Any: ...

    def generate_multimodal_json(
        self,
        prompt: str,
        parts: list[dict[str, Any]],
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 4096,
    ) -> Any: ...


class NullLLMClient:
    """No-op LLM client when running in pure local zero-API-key mode."""

    provider: str = "none"
    is_cloud: bool = False

    def available(self) -> bool:
        return False

    def generate_text(
        self,
        prompt: str,
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> str:
        raise RuntimeError("No LLM provider configured. Set BRAIN_LLM_PROVIDER=gemini or ollama.")

    def generate_json(
        self,
        prompt: str,
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 4096,
    ) -> Any:
        raise RuntimeError("No LLM provider configured. Set BRAIN_LLM_PROVIDER=gemini or ollama.")

    def generate_multimodal_json(
        self,
        prompt: str,
        parts: list[dict[str, Any]],
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 4096,
    ) -> Any:
        raise RuntimeError("No LLM provider configured. Set BRAIN_LLM_PROVIDER=gemini or ollama.")


class GeminiLLMClient:
    """Direct Gemini REST client using GEMINI_API_KEY (Paid Tier 1 + Batch API support)."""

    provider: str = "gemini"
    is_cloud: bool = True

    def __init__(
        self,
        api_key: str,
        *,
        model_fast: str = "gemini-2.5-flash",
        model_smart: str = "gemini-2.5-pro",
    ) -> None:
        self._api_key = api_key.strip()
        self.model_fast = (model_fast or "gemini-2.5-flash").removeprefix("models/")
        self.model_smart = (model_smart or "gemini-2.5-pro").removeprefix("models/")
        self.last_usage: dict[str, int] = {}

    def available(self) -> bool:
        return bool(self._api_key)

    def _model_for(self, profile: str) -> str:
        return self.model_smart if profile == "smart" else self.model_fast

    def _extract_text(self, resp: dict[str, Any]) -> str:
        usage = resp.get("usageMetadata") or {}
        self.last_usage = {
            "prompt_tokens": int(usage.get("promptTokenCount") or 0),
            "output_tokens": int(usage.get("candidatesTokenCount") or 0),
            "total_tokens": int(usage.get("totalTokenCount") or 0),
        }
        candidates = resp.get("candidates") or []
        if not candidates:
            raise RuntimeError("Gemini returned no candidates.")
        parts = ((candidates[0].get("content") or {}).get("parts")) or []
        chunks = [str(p.get("text") or "") for p in parts if "text" in p]
        return "\n".join(chunks).strip()

    def _call(
        self,
        parts: list[dict[str, Any]],
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
        json_mode: bool = False,
    ) -> str:
        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        model = self._model_for(profile)
        url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
        gen_cfg: dict[str, Any] = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": gen_cfg,
        }
        if system.strip():
            payload["systemInstruction"] = {"parts": [{"text": system.strip()}]}
        resp = _http_json(url, payload, headers={"x-goog-api-key": self._api_key}, timeout=90.0)
        return self._extract_text(resp)

    def generate_text(
        self,
        prompt: str,
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> str:
        return self._call(
            [{"text": prompt}],
            profile=profile,
            system=system,
            max_tokens=max_tokens,
            temperature=temperature,
            json_mode=False,
        )

    def generate_json(
        self,
        prompt: str,
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 4096,
    ) -> Any:
        raw = self._call(
            [{"text": prompt}],
            profile=profile,
            system=system,
            max_tokens=max_tokens,
            temperature=0.1,
            json_mode=True,
        )
        return json.loads(_strip_json_fences(raw))

    def generate_multimodal_json(
        self,
        prompt: str,
        parts: list[dict[str, Any]],
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 4096,
    ) -> Any:
        req_parts: list[dict[str, Any]] = []
        for p in parts:
            if "bytes" in p and "mime_type" in p:
                req_parts.append(
                    {
                        "inlineData": {
                            "mimeType": str(p["mime_type"]),
                            "data": base64.b64encode(p["bytes"]).decode("ascii"),
                        }
                    }
                )
            elif "text" in p:
                req_parts.append({"text": str(p["text"])})
        req_parts.append({"text": prompt})
        raw = self._call(
            req_parts,
            profile=profile,
            system=system,
            max_tokens=max_tokens,
            temperature=0.1,
            json_mode=True,
        )
        return json.loads(_strip_json_fences(raw))

    def submit_batch(
        self,
        inline_requests: list[dict[str, Any]],
        *,
        display_name: str = "second-brain-sleep",
        profile: str = "fast",
    ) -> dict[str, Any]:
        """Submit an async Gemini Batch API job (50% cost reduction)."""
        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        model = self._model_for(profile)
        url = f"{GEMINI_API_BASE}/models/{model}:batchGenerateContent"
        payload = {
            "batch": {
                "displayName": display_name,
                "inputConfig": {
                    "requests": {
                        "requests": [
                            {"request": r["request"], "metadata": {"key": r.get("key", str(i))}}
                            for i, r in enumerate(inline_requests)
                        ]
                    }
                },
            }
        }
        return _http_json(url, payload, headers={"x-goog-api-key": self._api_key}, timeout=60.0)


class OllamaLLMClient:
    """100% local Ollama client for privacy-first zero-cloud operation."""

    provider: str = "ollama"
    is_cloud: bool = False

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        *,
        model_fast: str = "llama3.2",
        model_smart: str = "qwen2.5:14b",
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_fast = model_fast
        self.model_smart = model_smart

    def available(self) -> bool:
        return bool(self.base_url)

    def _model_for(self, profile: str) -> str:
        return self.model_smart if profile == "smart" else self.model_fast

    def generate_text(
        self,
        prompt: str,
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 2048,
        temperature: float = 0.2,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self._model_for(profile),
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if system.strip():
            payload["system"] = system.strip()
        resp = _http_json(f"{self.base_url}/api/generate", payload, timeout=120.0)
        return str(resp.get("response") or "").strip()

    def generate_json(
        self,
        prompt: str,
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 4096,
    ) -> Any:
        payload: dict[str, Any] = {
            "model": self._model_for(profile),
            "prompt": prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": max_tokens},
        }
        if system.strip():
            payload["system"] = system.strip()
        resp = _http_json(f"{self.base_url}/api/generate", payload, timeout=120.0)
        return json.loads(_strip_json_fences(str(resp.get("response") or "{}")))

    def generate_multimodal_json(
        self,
        prompt: str,
        parts: list[dict[str, Any]],
        *,
        profile: str = "fast",
        system: str = "",
        max_tokens: int = 4096,
    ) -> Any:
        text_chunks = [str(p.get("text") or "") for p in parts if "text" in p]
        images = [
            base64.b64encode(p["bytes"]).decode("ascii")
            for p in parts
            if "bytes" in p and str(p.get("mime_type", "")).startswith("image/")
        ]
        full_prompt = ("\n\n".join(text_chunks) + "\n\n" + prompt).strip()
        payload: dict[str, Any] = {
            "model": self._model_for(profile),
            "prompt": full_prompt,
            "format": "json",
            "stream": False,
            "options": {"temperature": 0.1, "num_predict": max_tokens},
        }
        if images:
            payload["images"] = images
        if system.strip():
            payload["system"] = system.strip()
        resp = _http_json(f"{self.base_url}/api/generate", payload, timeout=120.0)
        return json.loads(_strip_json_fences(str(resp.get("response") or "{}")))


def build_llm_client(settings: Settings, *, provider_override: str = "") -> LLMClient:
    """Instantiate configured LLM client (`none`, `gemini`, `ollama`, or `auto`)."""
    prov = (provider_override or settings.llm_provider or "none").strip().lower()
    if prov == "auto":
        if settings.gemini_api_key or os.environ.get("GEMINI_API_KEY"):
            prov = "gemini"
        else:
            prov = "none"
    if prov in ("", "none", "off", "disabled"):
        return NullLLMClient()
    if prov == "gemini":
        key = settings.gemini_api_key or os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            return NullLLMClient()
        return GeminiLLMClient(
            api_key=key,
            model_fast=settings.llm_model_fast,
            model_smart=settings.llm_model_smart,
        )
    if prov == "ollama":
        return OllamaLLMClient(
            base_url=settings.ollama_base_url,
            model_fast=settings.llm_model_fast if not settings.llm_model_fast.startswith("gemini") else "llama3.2",
            model_smart=settings.llm_model_smart if not settings.llm_model_smart.startswith("gemini") else "qwen2.5:14b",
        )
    raise ValueError(f"Unsupported LLM provider '{prov}'. Supported: none, gemini, ollama, auto.")


def send_push_notification(
    url: str,
    title: str,
    body: str,
    *,
    link: str = "",
    token: str = "",
) -> dict[str, Any]:
    """Send a push notification to a self-hosted gateway (e.g., https://gateway.local/api/push/notify)."""
    if not url.strip():
        return {"sent": False, "reason": "push_notify_url not configured"}
    headers: dict[str, str] = {}
    if token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    payload: dict[str, Any] = {"title": title, "body": body}
    if link:
        payload["url"] = link
    try:
        resp = _http_json(url.strip(), payload, headers=headers, timeout=10.0)
        return {"sent": True, "response": resp}
    except Exception as exc:
        return {"sent": False, "error": str(exc)}
