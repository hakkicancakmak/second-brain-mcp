"""Markdown vault reader/writer with YAML frontmatter and atomic writes."""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .models import (
    TYPE_TO_FOLDER,
    VALID_MEMORY_TYPES,
    VALID_RELATION_TYPES,
    MemoryRecord,
    MemoryStatus,
    MemoryType,
    Visibility,
)
from .text_utils import slugify

_WIKILINK_RE = re.compile(r"\[\[([a-zA-Z0-9_.\-/]+)(?:\|([^\]]+))?\]\]")
_TYPE_PREFIX = {
    "decision": "dec",
    "bugfix": "fix",
    "pattern": "pat",
    "preference": "pref",
    "project": "proj",
    "note": "note",
}


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def compute_hash(text: str) -> str:
    """Compute SHA-256 hex digest of UTF-8 text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_wikilinks(body: str) -> list[str]:
    """Extract [[target]] or [[target|alias]] identifiers from markdown body."""
    seen: set[str] = set()
    links: list[str] = []
    for match in _WIKILINK_RE.finditer(body or ""):
        target = match.group(1).strip()
        if target and target not in seen:
            seen.add(target)
            links.append(target)
    return links


def extract_typed_wikilinks(body: str) -> list[dict[str, str]]:
    """Extract [[target|relation_type]] when alias matches a valid typed relation."""
    seen: set[tuple[str, str]] = set()
    relations: list[dict[str, str]] = []
    for match in _WIKILINK_RE.finditer(body or ""):
        target = match.group(1).strip()
        alias = (match.group(2) or "").strip().lower()
        if target and alias in VALID_RELATION_TYPES:
            key = (target, alias)
            if key not in seen:
                seen.add(key)
                relations.append({"target": target, "type": alias})
    return relations


def normalize_relations(raw: Any, self_id: str = "") -> list[dict[str, str]]:
    """Normalize relation entries into deduplicated {'target', 'type'} dicts."""
    if not raw or not isinstance(raw, list):
        return []
    seen: set[tuple[str, str]] = set()
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        target = str(item.get("target") or "").strip()
        if not target or target == self_id:
            continue
        rtype = str(item.get("type") or "related_to").strip().lower()
        if rtype not in VALID_RELATION_TYPES:
            rtype = "related_to"
        key = (target, rtype)
        if key not in seen:
            seen.add(key)
            out.append({"target": target, "type": rtype})
    return out


def normalize_source_refs(raw: Any) -> list[str]:
    """Normalize provenance references (file paths, PRs, commit hashes) into unique strings."""
    items = _ensure_list(raw)
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _fallback_summary(body: str, max_len: int = 180) -> str:
    """Derive a clean single-line summary truncated at a word boundary."""
    collapsed = re.sub(r"\s+", " ", body or "").strip()
    if len(collapsed) <= max_len:
        return collapsed
    cutoff = max(1, max_len - 3)
    head = collapsed[:cutoff]
    if cutoff < len(collapsed) and collapsed[cutoff] != " ":
        last_space = head.rfind(" ")
        if last_space > 0:
            head = head[:last_space]
    return f"{head.rstrip()}..."


def _ensure_list(value: Any) -> list[str]:
    if not value:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _parse_bool(value: Any, default: bool = True) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("false", "0", "no", "off"):
        return False
    if s in ("true", "1", "yes", "on"):
        return True
    return default


def _parse_frontmatter(raw: str) -> tuple[dict[str, Any], str]:
    """Split YAML frontmatter from markdown body."""
    if not raw.startswith("---"):
        return {}, raw.strip()
    lines = raw.splitlines()
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}, raw.strip()
    yaml_text = "\n".join(lines[1:end_idx])
    body = "\n".join(lines[end_idx + 1 :]).strip()
    parsed = yaml.safe_load(yaml_text) or {}
    if not isinstance(parsed, dict):
        parsed = {}
    return parsed, body


def _dump_markdown(meta: dict[str, Any], body: str) -> str:
    yaml_str = yaml.safe_dump(
        meta,
        allow_unicode=True,
        sort_keys=False,
        default_flow_style=False,
    ).strip()
    return f"---\n{yaml_str}\n---\n\n{body.strip()}\n"


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.stem}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class MarkdownVault:
    """Manages Markdown memory files on disk as the canonical source of truth."""

    def __init__(self, vault_dir: Path) -> None:
        self.vault_dir = vault_dir
        self.ensure_dirs()

    def ensure_dirs(self) -> None:
        """Create vault root and type subdirectories if missing."""
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        for folder in TYPE_TO_FOLDER.values():
            (self.vault_dir / folder).mkdir(parents=True, exist_ok=True)

    def generate_id(self, memory_type: MemoryType, title: str) -> str:
        """Generate a unique human-readable memory ID."""
        prefix = _TYPE_PREFIX.get(memory_type, "note")
        base_id = f"{prefix}-{slugify(title, max_len=40)}"
        folder = self.vault_dir / TYPE_TO_FOLDER[memory_type]
        if not (folder / f"{base_id}.md").exists():
            return base_id
        suffix = hashlib.sha256(f"{title}-{utc_now_iso()}".encode("utf-8")).hexdigest()[:6]
        return f"{base_id}-{suffix}"

    def path_for(self, memory_type: MemoryType, memory_id: str) -> Path:
        folder = TYPE_TO_FOLDER.get(memory_type, "notes")
        return self.vault_dir / folder / f"{memory_id}.md"

    def save_record(self, record: MemoryRecord) -> MemoryRecord:
        """Persist a MemoryRecord as Markdown with YAML frontmatter."""
        now = utc_now_iso()
        if not record.created_at:
            record.created_at = now
        record.updated_at = now

        extra_rels = list(record.relations)
        if record.supersedes:
            extra_rels.append({"target": record.supersedes, "type": "supersedes"})
        record.relations = normalize_relations(
            [*extra_rels, *extract_typed_wikilinks(record.body)],
            self_id=record.id,
        )
        record.source_refs = normalize_source_refs(record.source_refs)

        combined_links: list[str] = []
        for link in [
            *record.links,
            *(r["target"] for r in record.relations),
            *extract_wikilinks(record.body),
        ]:
            if link not in combined_links and link != record.id:
                combined_links.append(link)
        record.links = combined_links
        record.summary = record.summary.strip() or _fallback_summary(record.body)

        meta: dict[str, Any] = {
            "id": record.id,
            "title": record.title,
            "type": record.memory_type,
            "project": record.project,
            "status": record.status,
            "supersedes": record.supersedes,
            "visibility": record.visibility,
        }
        if not record.allow_cloud:
            meta["allow_cloud"] = False
        if record.valid_from:
            meta["valid_from"] = record.valid_from
        if record.valid_until:
            meta["valid_until"] = record.valid_until
        if record.expires_at:
            meta["expires_at"] = record.expires_at

        meta["summary"] = record.summary
        meta["tags"] = record.tags
        meta["keywords"] = record.keywords
        meta["links"] = record.links
        if record.relations:
            meta["relations"] = record.relations
        if record.source_refs:
            meta["source_refs"] = record.source_refs
        meta["created_at"] = record.created_at
        meta["updated_at"] = record.updated_at

        rendered = _dump_markdown(meta, record.body)
        target = Path(record.file_path) if record.file_path else self.path_for(record.memory_type, record.id)
        _atomic_write(target, rendered)
        record.file_path = str(target)
        record.content_hash = compute_hash(rendered)
        return record

    def read_file(self, path: Path) -> MemoryRecord:
        """Parse a Markdown file into a MemoryRecord."""
        raw = path.read_text(encoding="utf-8")
        meta, body = _parse_frontmatter(raw)

        raw_type = str(meta.get("type", "note")).strip().lower()
        memory_type: MemoryType = raw_type if raw_type in VALID_MEMORY_TYPES else "note"  # type: ignore[assignment]

        raw_status = str(meta.get("status", "active")).strip().lower()
        status: MemoryStatus = raw_status if raw_status in ("active", "superseded", "archived") else "active"  # type: ignore[assignment]

        raw_vis = str(meta.get("visibility", "shared")).strip().lower()
        visibility: Visibility = raw_vis if raw_vis in ("shared", "private") else "shared"  # type: ignore[assignment]

        allow_cloud = _parse_bool(meta.get("allow_cloud"), default=(visibility != "private"))
        if visibility == "private":
            allow_cloud = False

        mem_id = str(meta.get("id") or path.stem).strip()
        title = str(meta.get("title") or mem_id).strip()
        project_val = meta.get("project")
        project = str(project_val).strip() if project_val else None

        supersedes_val = meta.get("supersedes")
        supersedes = str(supersedes_val).strip() if supersedes_val else None

        raw_rels = list(meta.get("relations") or [])
        if supersedes:
            raw_rels.append({"target": supersedes, "type": "supersedes"})
        relations = normalize_relations(
            [*raw_rels, *extract_typed_wikilinks(body)],
            self_id=mem_id,
        )
        source_refs = normalize_source_refs(meta.get("source_refs"))

        links = _ensure_list(meta.get("links"))
        for target in [*(r["target"] for r in relations), *extract_wikilinks(body)]:
            if target not in links and target != mem_id:
                links.append(target)

        return MemoryRecord(
            id=mem_id,
            title=title,
            memory_type=memory_type,
            body=body,
            summary=str(meta.get("summary") or "").strip(),
            project=project,
            status=status,
            supersedes=supersedes,
            visibility=visibility,
            allow_cloud=allow_cloud,
            valid_from=str(meta.get("valid_from") or "").strip(),
            valid_until=str(meta.get("valid_until") or "").strip(),
            expires_at=str(meta.get("expires_at") or "").strip(),
            tags=_ensure_list(meta.get("tags")),
            keywords=_ensure_list(meta.get("keywords")),
            links=links,
            relations=relations,
            source_refs=source_refs,
            created_at=str(meta.get("created_at") or "").strip(),
            updated_at=str(meta.get("updated_at") or "").strip(),
            file_path=str(path),
            content_hash=compute_hash(raw),
        )

    def scan_all(self) -> list[MemoryRecord]:
        """Load all Markdown files from the vault (skipping hidden files/folders like .archive)."""
        records: list[MemoryRecord] = []
        for md_path in sorted(self.vault_dir.rglob("*.md")):
            if any(part.startswith(".") for part in md_path.relative_to(self.vault_dir).parts):
                continue
            try:
                records.append(self.read_file(md_path))
            except Exception:
                continue
        return records
