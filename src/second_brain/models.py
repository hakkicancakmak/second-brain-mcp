"""Domain models and pluggable embedder interface."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Protocol

MemoryType = Literal["decision", "bugfix", "pattern", "preference", "project", "note"]
MemoryStatus = Literal["active", "superseded", "archived"]
Visibility = Literal["shared", "private"]

VALID_MEMORY_TYPES: tuple[str, ...] = (
    "decision",
    "bugfix",
    "pattern",
    "preference",
    "project",
    "note",
)

VALID_RELATION_TYPES: tuple[str, ...] = (
    "related_to",
    "fixes",
    "causes",
    "depends_on",
    "contradicts",
    "part_of",
    "supersedes",
)

TYPE_TO_FOLDER: dict[str, str] = {
    "decision": "decisions",
    "bugfix": "bugfixes",
    "pattern": "patterns",
    "preference": "preferences",
    "project": "projects",
    "note": "notes",
}


@dataclass
class MemoryRecord:
    """Full memory record backed by a Markdown file in the vault."""

    id: str
    title: str
    memory_type: MemoryType
    body: str
    summary: str = ""
    project: str | None = None
    status: MemoryStatus = "active"
    supersedes: str | None = None
    visibility: Visibility = "shared"
    allow_cloud: bool = True
    valid_from: str = ""
    valid_until: str = ""
    expires_at: str = ""
    tags: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    links: list[str] = field(default_factory=list)
    relations: list[dict[str, str]] = field(default_factory=list)
    source_refs: list[str] = field(default_factory=list)
    created_at: str = ""
    updated_at: str = ""
    file_path: str = ""
    content_hash: str = ""
    access_count: int = 0
    last_accessed_at: str = ""


@dataclass
class MemorySummary:
    """Compact representation for token-efficient listing and project context."""

    id: str
    title: str
    memory_type: str
    project: str | None
    status: str
    summary: str
    tags: list[str]
    updated_at: str


@dataclass
class SearchResult:
    """Ranked search hit with optional 1-hop graph neighbors."""

    id: str
    title: str
    memory_type: str
    project: str | None
    summary: str
    tags: list[str]
    score: float
    updated_at: str
    related_ids: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SkillDocument:
    """Skill markdown document served via MCP resources, prompts, and SEP-2640."""

    name: str
    description: str
    content: str
    uri: str
    file_path: str
    frontmatter: dict[str, object] = field(default_factory=dict)
    digest: str = ""
    size: int = 0


class Embedder(Protocol):
    """Protocol for pluggable embedding providers (Gemini, local ONNX, Ollama, etc.)."""

    def embed_text(self, text: str) -> list[float]:
        """Return dense embedding vector for document text."""
        ...


class NullEmbedder:
    """Default no-op embedder when running in pure FTS5 + graph mode."""

    model_name: str = "none"
    is_cloud: bool = False

    def embed_text(self, text: str) -> list[float]:
        return []
