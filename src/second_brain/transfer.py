"""Export and import utilities for Second Brain vaults (JSONL, JSON, Markdown, and @modelcontextprotocol/server-memory)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .index import MemoryIndex
from .models import VALID_MEMORY_TYPES, MemoryType
from .security import detect_secret
from .vault import _parse_frontmatter


def export_memories(
    index: MemoryIndex,
    output_path: Path | None = None,
    *,
    fmt: str = "jsonl",
    include_inactive: bool = False,
    project: str | None = None,
    include_local_only: bool = False,
) -> dict[str, Any]:
    """Export non-private memories to JSONL, JSON, or a NotebookLM-ready Markdown bundle."""
    index.maybe_sync_vault()
    clauses = ["visibility != 'private'"]
    params: list[object] = []
    if not include_inactive:
        clauses.append("status = 'active'")
    if project:
        clauses.append("(LOWER(project) = LOWER(?) OR (project IS NULL AND memory_type = 'preference'))")
        params.append(project.strip())
    if fmt == "notebooklm" and not include_local_only:
        clauses.append("allow_cloud = 1")

    with index._lock:
        rows = index._conn.execute(
            f"""
            SELECT id, title, memory_type, project, status, supersedes, summary,
                   tags_json, keywords_json, links_json, relations_json, source_refs_json,
                   body, created_at, updated_at, allow_cloud
            FROM memories
            WHERE {' AND '.join(clauses)}
            ORDER BY memory_type ASC, updated_at DESC
            """,
            params,
        ).fetchall()

    items = [
        {
            "id": str(r["id"]),
            "title": str(r["title"]),
            "memory_type": str(r["memory_type"]),
            "project": r["project"],
            "status": str(r["status"]),
            "supersedes": r["supersedes"],
            "summary": str(r["summary"]),
            "tags": json.loads(r["tags_json"]),
            "keywords": json.loads(r["keywords_json"]),
            "links": json.loads(r["links_json"]),
            "relations": json.loads(r["relations_json"]),
            "source_refs": json.loads(r["source_refs_json"]),
            "content": str(r["body"]),
            "created_at": str(r["created_at"]),
            "updated_at": str(r["updated_at"]),
        }
        for r in rows
    ]

    if fmt == "notebooklm":
        exported_ids = {it["id"] for it in items}
        scope_title = f"Project: {project}" if project else "All Cloud-Safe Memories"
        sections: list[str] = [
            f"# Second Brain Knowledge Bundle — {scope_title}",
            "",
            f"- **Included memories:** {len(items)} (strictly excludes `private` and `allow_cloud: false` notes)",
            "- **Optimized for:** Gemini Notebook (NotebookLM) Audio Overview & Deep Synthesis",
            "",
            "## Table of Contents",
        ]
        for idx_i, it in enumerate(items, start=1):
            sections.append(f"{idx_i}. **[{it['memory_type']}]** {it['title']} (`{it['id']}`)")
        sections.append("")
        grouped: dict[str, list[dict[str, Any]]] = {}
        for it in items:
            grouped.setdefault(it["memory_type"], []).append(it)
        for mtype in ("project", "decision", "pattern", "bugfix", "preference", "note"):
            group_items = grouped.get(mtype) or []
            if not group_items:
                continue
            sections.append(f"## {mtype.title()}s ({len(group_items)})")
            sections.append("")
            for it in group_items:
                sections.append(f"### {it['title']}")
                meta_bits = [f"ID: `{it['id']}`", f"Project: `{it['project'] or 'global'}`", f"Updated: `{it['updated_at'][:10]}`"]
                if it["tags"]:
                    meta_bits.append("Tags: " + ", ".join(it["tags"]))
                sections.append("_" + " | ".join(meta_bits) + "_")
                if it["summary"]:
                    sections.append(f"> {it['summary']}")
                sections.append("")
                sections.append(it["content"])
                if it["relations"]:
                    safe_rels = [r for r in it["relations"] if r.get("target") in exported_ids]
                    if safe_rels:
                        rel_str = ", ".join(f"`{r['type']}` -> `{r['target']}`" for r in safe_rels)
                        sections.append(f"\n**Relations:** {rel_str}")
                sections.append("\n---\n")
        rendered = "\n".join(sections).strip() + "\n"
    elif fmt == "json":
        rendered = json.dumps(items, indent=2, ensure_ascii=False) + "\n"
    else:
        rendered = "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + ("\n" if items else "")

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")

    return {
        "count": len(items),
        "format": fmt,
        "output": str(output_path) if output_path else None,
        "payload": None if output_path else rendered,
    }


def _detect_format(source_path: Path) -> str:
    if source_path.is_dir():
        return "markdown"
    raw = source_path.read_text(encoding="utf-8").strip()
    if not raw:
        return "jsonl"
    if raw.startswith("["):
        return "jsonl"
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict) and obj.get("type") in ("entity", "relation"):
            return "server-memory"
        break
    return "jsonl"


def import_memories(
    index: MemoryIndex,
    source_path: Path,
    *,
    fmt: str = "auto",
    default_project: str | None = None,
) -> dict[str, int]:
    """Import memories from JSONL/JSON, @modelcontextprotocol/server-memory JSONL, or a Markdown folder."""
    resolved_fmt = _detect_format(source_path) if fmt == "auto" else fmt
    imported = 0
    skipped_duplicates = 0
    skipped_secrets = 0
    relations_linked = 0

    def _safe_save(
        *,
        title: str,
        content: str,
        memory_type: MemoryType = "note",
        summary: str = "",
        project: str | None = None,
        tags: list[str] | None = None,
        keywords: list[str] | None = None,
        source_refs: list[str] | None = None,
    ):
        nonlocal imported, skipped_duplicates, skipped_secrets
        if detect_secret(title, summary, content):
            skipped_secrets += 1
            return None
        if index.find_duplicate(title=title, project=project, memory_type=memory_type) is not None:
            skipped_duplicates += 1
            return None
        rec = index.remember(
            title=title,
            content=content,
            memory_type=memory_type,
            summary=summary,
            project=project,
            tags=tags,
            keywords=keywords,
            source_refs=source_refs,
        )
        imported += 1
        return rec

    if resolved_fmt == "markdown":
        for md in sorted(source_path.rglob("*.md")):
            if any(part.startswith(".") for part in md.relative_to(source_path).parts):
                continue
            raw = md.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw)
            title = str(meta.get("title") or md.stem).strip()
            raw_type = str(meta.get("type") or "note").strip().lower()
            mtype: MemoryType = raw_type if raw_type in VALID_MEMORY_TYPES else "note"  # type: ignore[assignment]
            proj_raw = meta.get("project")
            proj = str(proj_raw).strip() if proj_raw else default_project
            _safe_save(
                title=title,
                content=body or title,
                memory_type=mtype,
                summary=str(meta.get("summary") or "").strip(),
                project=proj,
                tags=meta.get("tags") if isinstance(meta.get("tags"), list) else None,
                keywords=meta.get("keywords") if isinstance(meta.get("keywords"), list) else None,
                source_refs=meta.get("source_refs") if isinstance(meta.get("source_refs"), list) else None,
            )
    elif resolved_fmt == "server-memory":
        raw = source_path.read_text(encoding="utf-8")
        entities: list[dict[str, Any]] = []
        relations: list[dict[str, Any]] = []
        for line in raw.splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("type") == "entity":
                entities.append(obj)
            elif obj.get("type") == "relation":
                relations.append(obj)

        name_to_id: dict[str, str] = {}
        for ent in entities:
            name = str(ent.get("name") or "").strip()
            if not name:
                continue
            entity_type = str(ent.get("entityType") or "note").strip().lower()
            obs = [str(o).strip() for o in (ent.get("observations") or []) if str(o).strip()]
            body = "\n".join(f"- {o}" for o in obs) if obs else name
            rec = _safe_save(
                title=name,
                content=body,
                memory_type="note",
                project=default_project,
                tags=[entity_type] if entity_type else None,
                keywords=[name, entity_type] if entity_type else [name],
            )
            if rec is not None:
                name_to_id[name] = rec.id

        for rel in relations:
            src_name = str(rel.get("from") or "").strip()
            dst_name = str(rel.get("to") or "").strip()
            rel_type = str(rel.get("relationType") or "related_to").strip().lower().replace(" ", "_")
            src_id = name_to_id.get(src_name)
            dst_id = name_to_id.get(dst_name)
            if src_id and dst_id and src_id != dst_id:
                existing = index.read_memory(src_id)
                if existing is not None:
                    new_links = [*existing.links, dst_id]
                    new_rels = [*existing.relations, {"target": dst_id, "type": rel_type}]
                    index.update_memory(src_id, links=new_links, relations=new_rels)
                    relations_linked += 1
    else:
        raw = source_path.read_text(encoding="utf-8").strip()
        items: list[dict[str, Any]] = []
        if raw.startswith("["):
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                items = [x for x in parsed if isinstance(x, dict)]
        elif raw:
            items = [json.loads(line) for line in raw.splitlines() if line.strip()]

        for item in items:
            title = str(item.get("title") or "").strip()
            content = str(item.get("content") or item.get("body") or "").strip()
            if not title or not content:
                continue
            raw_type = str(item.get("memory_type") or item.get("type") or "note").strip().lower()
            mtype = raw_type if raw_type in VALID_MEMORY_TYPES else "note"  # type: ignore[assignment]
            proj = item.get("project") if item.get("project") is not None else default_project
            _safe_save(
                title=title,
                content=content,
                memory_type=mtype,
                summary=str(item.get("summary") or "").strip(),
                project=str(proj).strip() if proj else None,
                tags=item.get("tags"),
                keywords=item.get("keywords"),
                source_refs=item.get("source_refs"),
            )

    return {
        "format": resolved_fmt,
        "imported": imported,
        "skipped_duplicates": skipped_duplicates,
        "skipped_secrets": skipped_secrets,
        "relations_linked": relations_linked,
    }
