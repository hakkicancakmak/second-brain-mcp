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

        return cls(
            vault_dir=Path(vault_raw).expanduser().resolve(),
            db_path=Path(db_raw).expanduser().resolve(),
            skills_dir=Path(skills_raw).expanduser().resolve(),
            host=get("BRAIN_HOST", "127.0.0.1"),
            port=int(get("BRAIN_PORT", "8765")),
            auth_token=get("BRAIN_AUTH_TOKEN", "").strip(),
            embedding_provider=get("BRAIN_EMBEDDING_PROVIDER", "none").strip().lower(),
            embedding_model=get("BRAIN_EMBEDDING_MODEL", "").strip(),
            min_score=float(get("BRAIN_MIN_SCORE", "0.15")),
            backup_repo=get("BRAIN_BACKUP_REPO", "").strip(),
        )
