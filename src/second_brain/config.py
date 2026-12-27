"""Configuration management for Second Brain MCP."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without mutating os.environ."""
    if not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        if key:
            values[key] = val
    return values


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables (and optional .env)."""

    vault_dir: Path
    db_path: Path
    skills_dir: Path
    host: str = "127.0.0.1"
    port: int = 8765
    auth_token: str = ""
    embedding_provider: str = "none"
    embedding_model: str = ""
    embedding_dims: int = 768
    llm_provider: str = "none"
    llm_model_fast: str = "gemini-2.5-flash"
    llm_model_smart: str = "gemini-2.5-pro"
    gemini_api_key: str = ""
    ollama_base_url: str = "http://127.0.0.1:11434"
    raw_dir: str = ""
    push_notify_url: str = ""
    push_notify_token: str = ""
    trust_tailscale_header: bool = False
    min_score: float = 0.15
    backup_repo: str = ""

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> Settings:
        """Build settings from environment variables with .env fallback."""
        if base_dir is not None:
            root = base_dir
        elif (Path.cwd() / "vault").exists():
            root = Path.cwd()
        else:
            root = Path.home() / ".second-brain"

        dotenv = _load_dotenv(root / ".env")

        def get(key: str, default: str) -> str:
            if key in os.environ:
                return os.environ[key]
            return dotenv.get(key, default)

        vault_raw = get("BRAIN_VAULT_DIR", str(root / "vault"))
        db_raw = get("BRAIN_DB_PATH", str(root / "data" / "brain.db"))
        skills_raw = get("BRAIN_SKILLS_DIR", str(root / "skills"))
        trust_ts_raw = get("BRAIN_TRUST_TAILSCALE_HEADER", "").strip().lower()

        return cls(
            vault_dir=Path(vault_raw).expanduser().resolve(),
            db_path=Path(db_raw).expanduser().resolve(),
            skills_dir=Path(skills_raw).expanduser().resolve(),
            host=get("BRAIN_HOST", "127.0.0.1"),
            port=int(get("BRAIN_PORT", "8765")),
            auth_token=get("BRAIN_AUTH_TOKEN", "").strip(),
            embedding_provider=get("BRAIN_EMBEDDING_PROVIDER", "none").strip().lower(),
            embedding_model=get("BRAIN_EMBEDDING_MODEL", "").strip(),
            embedding_dims=int(get("BRAIN_EMBEDDING_DIMS", "768")),
            llm_provider=get("BRAIN_LLM_PROVIDER", "none").strip().lower(),
            llm_model_fast=get("BRAIN_LLM_MODEL_FAST", get("LLM_MODEL_FAST", "gemini-2.5-flash")).strip(),
            llm_model_smart=get("BRAIN_LLM_MODEL_SMART", get("LLM_MODEL_SMART", "gemini-2.5-pro")).strip(),
            gemini_api_key=get("GEMINI_API_KEY", "").strip(),
            ollama_base_url=get("BRAIN_OLLAMA_URL", "http://127.0.0.1:11434").strip().rstrip("/"),
            raw_dir=get("BRAIN_RAW_DIR", "").strip(),
            push_notify_url=get("BRAIN_PUSH_NOTIFY_URL", "").strip(),
            push_notify_token=get("BRAIN_PUSH_NOTIFY_TOKEN", "").strip(),
            trust_tailscale_header=trust_ts_raw in ("1", "true", "yes"),
            min_score=float(get("BRAIN_MIN_SCORE", "0.15")),
            backup_repo=get("BRAIN_BACKUP_REPO", "").strip(),
        )
