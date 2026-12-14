"""Streamable HTTP MCP server with Bearer auth, /health, tools, resources, and prompts."""

from __future__ import annotations

import hmac
import json
from dataclasses import asdict
from typing import Annotated, Any

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field
from starlette.responses import JSONResponse

from .config import Settings
from .embeddings import build_embedder
from .index import MemoryIndex
from .models import VALID_MEMORY_TYPES, MemoryType, Visibility
from .security import detect_secret, validate_memory_input
from .skills_extension import SkillsExtension
from .skills_loader import load_skills
from .vault import MarkdownVault
from .web_ui import EXPLORER_URI, build_memory_detail, load_explorer_html

SERVER_INSTRUCTIONS = """\
You are connected to the user's central Second Brain (Markdown + FTS5).
1. At the start of a project task, call `get_project_context(project)` or `recall(query, project)`.
2. Use `list_memories(project, memory_type)` to browse recent memories or all preferences.
3. Call `read_memory(memory_id)` to inspect full details of relevant hits.
4. Keep every note short and atomic (10-30 lines). Never dump raw logs, full source files, or chat transcripts.
5. Save important architectural decisions, non-obvious bugfixes, reusable patterns/specs/workflows (`pattern`), and user preferences with `remember(...)`.
   Use consistent lowercase English kebab-case `tags` alongside 5-8 bilingual `keywords` (in the user's language + English synonyms) so searches work seamlessly across languages.
6. Use `update_memory(memory_id, ...)` to refine/append/reclassify an existing note, and `supersede_memory(old_id, ...)` when a new decision replaces an older one (avoid duplicates).
7. Never store secrets, passwords, API keys, or tokens.
8. For full playbooks, read MCP resources under `skill://second-brain/<name>/SKILL.md`.\
"""


def _compact_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Drop None and empty list fields to save context tokens without losing info."""
    return {k: v for k, v in data.items() if v is not None and v != []}


def create_mcp_server(settings: Settings) -> tuple[MCPServer, MemoryIndex]:
    """Build and configure the MCPServer instance and its backing MemoryIndex."""
    vault = MarkdownVault(settings.vault_dir)
    embedder = build_embedder(settings.embedding_provider, settings.embedding_model)
    index = MemoryIndex(
        vault=vault,
        db_path=settings.db_path,
        min_score=settings.min_score,
        embedder=embedder,
        sync_cooldown_sec=1.5,
    )
    index.sync_vault()

    skills = load_skills(settings.skills_dir)
    skills_by_name = {s.name: s for s in skills}

    mcp = MCPServer(
        name="second-brain",
        instructions=SERVER_INSTRUCTIONS,
        version="0.3.0",
        extensions=[SkillsExtension(settings.skills_dir)],
    )

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Get Project Context",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def get_project_context(
        project: Annotated[
            str,
            Field(description="Exact project or repository name to load active context for (required)."),
        ],
        limit: Annotated[
            int,
            Field(
                description="Maximum number of candidate memories before budget trimming (clamped 1-30, default 12)."
            ),
        ] = 12,
        budget_chars: Annotated[
            int,
            Field(
                description="Soft character budget for serialized memory summaries (clamped 500-32000, default 6000)."
            ),
        ] = 6000,
    ) -> dict[str, Any]:
        """Load an aggregate, character-budgeted bundle of active decisions, patterns, project summary, and global preferences for a project.

        Use at the start of a project task instead of recall or list_memories; private and archived notes are excluded, and `omitted` reports trimmed items.
        """
        items = index.get_project_context(project=project, limit=max(1, min(limit, 30)))
        budget = max(500, min(budget_chars, 32000))
        kept: list[dict[str, Any]] = []
        used = 0
        for item in items:
            compact = _compact_dict(asdict(item))
            item_len = len(json.dumps(compact, ensure_ascii=False))
            if kept and (used + item_len) > budget:
                break
            kept.append(compact)
            used += item_len

        result: dict[str, Any] = {
            "project": project,
            "count": len(kept),
            "memories": kept,
        }
        omitted = len(items) - len(kept)
        if omitted > 0:
            result["omitted"] = omitted
        return result

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Recall Memories",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def recall(
        query: Annotated[
            str,
            Field(description="Search query string in any language (normalized with Unicode folding and CJK segmentation)."),
        ],
        project: Annotated[
            str | None,
            Field(
                description="Optional project scope; boosts matching project notes while still allowing global memories (null searches all)."
            ),
        ] = None,
        memory_type: Annotated[
            str | None,
            Field(
                description="Optional type filter: decision, bugfix, pattern, preference, project, or note (null searches all types)."
            ),
        ] = None,
        tags: Annotated[
            list[str] | None,
            Field(description="Optional list of required tags; all specified tags must match (case/diacritic-insensitive)."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Maximum ranked results to return (clamped 1-20, default 5)."),
        ] = 5,
    ) -> dict[str, Any]:
        """Search active, non-private memories by keyword relevance using weighted BM25 ranking and 1-hop graph links.

        Use for topic/question lookup instead of list_memories (unfiltered chronological browse) or get_project_context (full project brief); returns summaries only, so follow with read_memory for full content.
        """
        if memory_type and memory_type not in VALID_MEMORY_TYPES:
            return {"error": f"Invalid memory_type '{memory_type}'. Valid: {', '.join(VALID_MEMORY_TYPES)}"}
        results = index.recall(
            query=query,
            project=project,
            memory_type=memory_type,
            tags=tags,
            limit=max(1, min(limit, 20)),
        )
        return {
            "query": query,
            "project": project,
            "count": len(results),
            "results": [_compact_dict(asdict(r)) for r in results],
        }

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Read Memory",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def read_memory(
        memory_id: Annotated[
            str,
            Field(description="Unique memory ID (e.g., 'dec-use-redis-streams') returned by recall, list_memories, or remember."),
        ],
        max_chars: Annotated[
            int,
            Field(description="Maximum body characters to return per page (clamped 200-100000, default 8000)."),
        ] = 8000,
        offset: Annotated[
            int,
            Field(description="Zero-based character offset for paginating long memory bodies (default 0; use `next_offset` if `truncated`)."),
        ] = 0,
    ) -> dict[str, Any]:
        """Read the full Markdown body and metadata of a single non-private memory by ID, with offset/max_chars pagination.

        Use after recall, list_memories, or get_project_context to inspect full details; returns `found: false` for missing or private memories without modifying state.
        """
        rec = index.read_memory(memory_id)
        if rec is None or rec.visibility == "private":
            return {"found": False, "memory_id": memory_id}

        start = max(0, offset)
        cap = max(200, min(max_chars, 100000))
        full_body = rec.body
        body_slice = full_body[start : start + cap]
        truncated = (start + cap) < len(full_body)

        mem_payload: dict[str, Any] = _compact_dict(
            {
                "id": rec.id,
                "title": rec.title,
                "type": rec.memory_type,
                "project": rec.project,
                "status": rec.status,
                "supersedes": rec.supersedes,
                "summary": rec.summary,
                "tags": rec.tags,
                "keywords": rec.keywords,
                "links": rec.links,
                "relations": rec.relations,
                "source_refs": rec.source_refs,
                "created_at": rec.created_at,
                "updated_at": rec.updated_at,
                "body": body_slice,
            }
        )
        if truncated:
            mem_payload["truncated"] = True
            mem_payload["next_offset"] = start + cap
            mem_payload["total_chars"] = len(full_body)
        return {"found": True, "memory": mem_payload}

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Remember (Save New Memory)",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def remember(
        title: Annotated[
            str,
            Field(description="Concise note title (max 500 chars); checked for active duplicates in the same scope unless allow_duplicate=True."),
        ],
        content: Annotated[
            str,
            Field(description="Atomic Markdown body (recommended 10-30 lines, max 100 KB; secrets/credentials are rejected)."),
        ],
        memory_type: Annotated[
            str,
            Field(description="Category: decision, bugfix, pattern, preference, project, or note (default 'note')."),
        ] = "note",
        summary: Annotated[
            str,
            Field(description="Optional 1-2 sentence summary (max 1000 chars); auto-derived from content if omitted."),
        ] = "",
        project: Annotated[
            str | None,
            Field(description="Optional project/repo name; use null for global notes such as user preferences."),
        ] = None,
        tags: Annotated[
            list[str] | None,
            Field(description="Optional list of short categorical tags (max 50 items)."),
        ] = None,
        keywords: Annotated[
            list[str] | None,
            Field(description="5-8 multilingual search keywords (English + user language) to improve recall across languages."),
        ] = None,
        links: Annotated[
            list[str] | None,
            Field(description="Optional list of related memory IDs to create 1-hop graph links."),
        ] = None,
        relations: Annotated[
            list[dict[str, str]] | None,
            Field(
                description=(
                    "Optional typed graph relations, e.g. [{'target': '<id>', 'type': 'fixes|causes|depends_on|contradicts|part_of|related_to'}]."
                )
            ),
        ] = None,
        source_refs: Annotated[
            list[str] | None,
            Field(description="Optional provenance references (file paths, PRs, commit hashes) indexed for lookup."),
        ] = None,
        visibility: Annotated[
            str,
            Field(description="'shared' (default, indexed for recall) or 'private' (isolated from shared recall, list, and UI)."),
        ] = "shared",
        allow_duplicate: Annotated[
            bool,
            Field(description="Set True to save even if an active memory with the same normalized title exists (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Save a new atomic memory as a Markdown file and index it in SQLite FTS5.

        Use for net-new memories only — use update_memory to edit an existing note or supersede_memory to replace an outdated decision; rejects credentials and duplicate active titles unless `allow_duplicate=True`.
        """
        size_err = validate_memory_input(
            title=title,
            content=content,
            summary=summary,
            tags=tags,
            keywords=keywords,
            links=links,
        )
        if size_err:
            return {"saved": False, "error": size_err}
        secret_kind = detect_secret(title, summary, content)
        if secret_kind:
            return {
                "saved": False,
                "error": f"Refused to save: detected potential {secret_kind}. Never store credentials.",
            }

        mtype: MemoryType = memory_type if memory_type in VALID_MEMORY_TYPES else "note"  # type: ignore[assignment]
        vis: Visibility = visibility if visibility in ("shared", "private") else "shared"  # type: ignore[assignment]

        if not allow_duplicate and vis != "private":
            dup = index.find_duplicate(title=title, project=project, memory_type=mtype)
            if dup is not None:
                return {
                    "saved": False,
                    "duplicate_of": dup.id,
                    "duplicate_title": dup.title,
                    "error": (
                        f"An active memory with the same title already exists ('{dup.id}'). "
                        "Use update_memory or supersede_memory instead, or pass allow_duplicate=True."
                    ),
                }

        rec = index.remember(
            title=title,
            content=content,
            memory_type=mtype,
            summary=summary,
            project=project,
            tags=tags,
            keywords=keywords,
            links=links,
            relations=relations,
            source_refs=source_refs,
            visibility=vis,
        )
        return {
            "saved": True,
            "id": rec.id,
            "type": rec.memory_type,
            "project": rec.project,
        }

    @mcp.tool(
        annotations=ToolAnnotations(
            title="List Memories",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def list_memories(
        project: Annotated[
            str | None,
            Field(description="Optional project name filter (null lists across all projects and global notes)."),
        ] = None,
        memory_type: Annotated[
            str | None,
            Field(description="Optional type filter: decision, bugfix, pattern, preference, project, or note (null lists all types)."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Maximum recent active memories to return, ordered newest first (clamped 1-50, default 20)."),
        ] = 20,
    ) -> dict[str, Any]:
        """List recent active, non-private memories sorted by last updated time, optionally filtered by project or memory_type.

        Use for browsing recent notes or enumerating preferences when you have no search query; use recall for keyword search or get_project_context for a project brief.
        """
        if memory_type and memory_type not in VALID_MEMORY_TYPES:
            return {"error": f"Invalid memory_type '{memory_type}'. Valid: {', '.join(VALID_MEMORY_TYPES)}"}
        items = index.list_memories(
            project=project,
            memory_type=memory_type,
            limit=max(1, min(limit, 50)),
        )
        return {
            "project": project,
            "memory_type": memory_type,
            "count": len(items),
            "memories": [_compact_dict(asdict(item)) for item in items],
        }

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Update Memory",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def update_memory(
        memory_id: Annotated[
            str,
            Field(description="ID of the existing non-private memory to modify (required; returns updated=False if missing/private)."),
        ],
        title: Annotated[
            str | None,
            Field(description="New title (max 500 chars); omit or pass null to preserve existing title."),
        ] = None,
        content: Annotated[
            str | None,
            Field(description="Full Markdown body that OVERWRITES existing content; omit or pass null to preserve body (use append_content to add)."),
        ] = None,
        append_content: Annotated[
            str | None,
            Field(description="Markdown snippet APPENDED to the end of existing body when `content` is null."),
        ] = None,
        summary: Annotated[
            str | None,
            Field(description="New 1-2 sentence summary (max 1000 chars); omit or pass null to preserve existing summary."),
        ] = None,
        memory_type: Annotated[
            str | None,
            Field(description="New category (decision, bugfix, pattern, preference, project, note); null preserves existing type."),
        ] = None,
        project: Annotated[
            str | None,
            Field(description="New project name; pass empty string '' to clear project to global, or null to preserve existing project."),
        ] = None,
        tags: Annotated[
            list[str] | None,
            Field(description="Replacement tag list (overwrites existing tags when provided; null preserves existing tags)."),
        ] = None,
        keywords: Annotated[
            list[str] | None,
            Field(description="Replacement multilingual keyword list (overwrites existing keywords when provided; null preserves existing)."),
        ] = None,
        links: Annotated[
            list[str] | None,
            Field(description="Replacement list of linked memory IDs (overwrites existing links when provided; null preserves existing)."),
        ] = None,
        relations: Annotated[
            list[dict[str, str]] | None,
            Field(
                description="Replacement typed relation list [{'target': '<id>', 'type': '...'}]; null preserves existing relations."
            ),
        ] = None,
        source_refs: Annotated[
            list[str] | None,
            Field(description="Replacement provenance references (file paths, PRs, commits); null preserves existing refs."),
        ] = None,
    ) -> dict[str, Any]:
        """Update an existing non-private memory in-place on disk and re-index it.

        Omitted or null parameters preserve existing values, `content` overwrites the body while `append_content` appends to it, and `project=""` clears project scope; use supersede_memory instead when replacing a decision with history, and note that secrets are rejected.
        """
        if memory_type is not None and memory_type not in VALID_MEMORY_TYPES:
            return {
                "updated": False,
                "error": f"Invalid memory_type '{memory_type}'. Valid: {', '.join(VALID_MEMORY_TYPES)}",
            }

        existing = index.read_memory(memory_id)
        if existing is None or existing.visibility == "private":
            return {"updated": False, "error": f"Memory not found: {memory_id}"}

        combined_body = (
            f"{existing.body}\n\n{append_content.strip()}".strip()
            if (content is None and append_content is not None and append_content.strip())
            else content
        )
        size_err = validate_memory_input(
            title=title,
            content=combined_body,
            summary=summary,
            tags=tags,
            keywords=keywords,
            links=links,
        )
        if size_err:
            return {"updated": False, "error": size_err}
        secret_kind = detect_secret(title, summary, content, append_content)
        if secret_kind:
            return {
                "updated": False,
                "error": f"Refused to update: detected potential {secret_kind}. Never store credentials.",
            }

        try:
            rec = index.update_memory(
                memory_id=memory_id,
                title=title,
                content=content,
                append_content=append_content,
                summary=summary,
                memory_type=memory_type,
                project=project,
                tags=tags,
                keywords=keywords,
                links=links,
                relations=relations,
                source_refs=source_refs,
            )
        except ValueError as exc:
            return {"updated": False, "error": str(exc)}
        return {
            "updated": True,
            "id": rec.id,
            "type": rec.memory_type,
            "project": rec.project,
            "updated_at": rec.updated_at,
        }

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Supersede Memory",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def supersede_memory(
        old_id: Annotated[
            str,
            Field(description="ID of the outdated active non-private memory being replaced (marked 'superseded', never deleted)."),
        ],
        title: Annotated[
            str,
            Field(description="Title for the replacement memory (max 500 chars)."),
        ],
        content: Annotated[
            str,
            Field(description="Full Markdown body for the new memory (max 100 KB; secrets are rejected)."),
        ],
        summary: Annotated[
            str,
            Field(description="Optional 1-2 sentence summary (max 1000 chars); auto-derived from content if omitted."),
        ] = "",
        tags: Annotated[
            list[str] | None,
            Field(description="Optional tags for the new memory; inherits old memory's tags if omitted."),
        ] = None,
        keywords: Annotated[
            list[str] | None,
            Field(description="5-8 multilingual keywords for the new memory to support cross-language recall."),
        ] = None,
    ) -> dict[str, Any]:
        """Replace an outdated memory by creating a linked successor and marking the old memory as superseded.

        Use instead of update_memory when a past architectural decision changes so history is preserved while recall surfaces only the new decision; fails if `old_id` is missing/private or contains secrets.
        """
        existing = index.read_memory(old_id)
        if existing is None or existing.visibility == "private":
            return {"saved": False, "error": f"Memory not found: {old_id}"}

        size_err = validate_memory_input(
            title=title,
            content=content,
            summary=summary,
            tags=tags,
            keywords=keywords,
        )
        if size_err:
            return {"saved": False, "error": size_err}
        secret_kind = detect_secret(title, summary, content)
        if secret_kind:
            return {
                "saved": False,
                "error": f"Refused to save: detected potential {secret_kind}. Never store credentials.",
            }

        try:
            new_rec = index.supersede_memory(
                old_id=old_id,
                title=title,
                content=content,
                summary=summary,
                tags=tags,
                keywords=keywords,
            )
        except ValueError as exc:
            return {"saved": False, "error": str(exc)}
        return {
            "saved": True,
            "id": new_rec.id,
            "supersedes": old_id,
            "project": new_rec.project,
        }

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Forget (Archive) Memory",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def forget_memory(
        memory_id: Annotated[
            str,
            Field(description="ID of the non-private memory to archive (returns archived=False if missing or private)."),
        ],
        reason: Annotated[
            str,
            Field(description="Optional short explanation recorded when archiving the memory (default '')."),
        ] = "",
    ) -> dict[str, Any]:
        """Archive a memory non-destructively (`status: archived`) so it is excluded from recall, list_memories, and project context.

        The Markdown file stays on disk (never hard-deleted); use supersede_memory instead when replacing an outdated decision with a new one.
        """
        existing = index.read_memory(memory_id)
        if existing is None or existing.visibility == "private":
            return {"archived": False, "error": f"Memory not found: {memory_id}"}
        try:
            rec = index.forget_memory(memory_id=memory_id, reason=reason)
        except ValueError as exc:
            return {"archived": False, "error": str(exc)}
        return {"archived": True, "id": rec.id, "status": rec.status}

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Restore Memory",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def restore_memory(
        memory_id: Annotated[
            str,
            Field(description="ID of the archived or superseded non-private memory to restore back to active status."),
        ],
    ) -> dict[str, Any]:
        """Restore an archived or superseded memory back to `status: active` so it appears in recall, list_memories, and project context again.

        Idempotent on already-active memories; use forget_memory to archive again or supersede_memory to replace with a newer note. Returns `restored: false` for missing or private IDs.
        """
        existing = index.read_memory(memory_id)
        if existing is None or existing.visibility == "private":
            return {"restored": False, "error": f"Memory not found: {memory_id}"}
        try:
            rec, already_active = index.restore_memory(memory_id)
        except ValueError as exc:
            return {"restored": False, "error": str(exc)}
        return {
            "restored": True,
            "id": rec.id,
            "status": rec.status,
            "already_active": already_active,
        }

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Brain Health",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def brain_health() -> dict[str, Any]:
        """Return read-only vault health metrics: note counts, missing summaries, untagged notes, broken links, orphan IDs, potential duplicates, and largest files.

        Use for diagnostics and vault hygiene audits; makes no modifications to disk or index.
        """
        return index.brain_health()

    # MCP App UI (SEP-1865): resource + entrypoint tool + app-only data tools
    @mcp.resource(
        EXPLORER_URI,
        name="second-brain-explorer",
        title="Second Brain Explorer",
        description="Interactive graph and note explorer UI for Second Brain MCP",
        mime_type="text/html;profile=mcp-app",
        meta={"ui": {"prefersBorder": False}},
    )
    def read_explorer_ui() -> str:
        return load_explorer_html()

    pane_meta = {
        "ui": {"resourceUri": EXPLORER_URI},
        "com.google.antigravity/ui": {
            "entrypoints": [
                {"type": "aux_pane", "title": "Second Brain"},
                {"type": "global", "title": "Second Brain"},
            ]
        },
    }

    @mcp.tool(
        name="open_brain_ui",
        title="Open Second Brain Explorer",
        description=(
            "Open the interactive Second Brain Explorer UI (`ui://`) to browse notes, wikilink connections, "
            "and supersedes chains visually; read-only and accepts empty arguments for default view."
        ),
        annotations=ToolAnnotations(
            title="Open Second Brain Explorer",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        meta=pane_meta,
    )
    def open_brain_ui(
        project: Annotated[
            str | None,
            Field(description="Optional project name to pre-filter the graph (null shows all projects)."),
        ] = None,
        memory_id: Annotated[
            str | None,
            Field(description="Optional memory ID to pre-select and open in the detail drawer (null opens overview)."),
        ] = None,
        include_inactive: Annotated[
            bool,
            Field(description="Include archived and superseded memories in the graph (default False)."),
        ] = False,
    ) -> CallToolResult:
        """Open the interactive Second Brain graph and note explorer UI."""
        graph = index.get_graph(project=project, include_inactive=include_inactive)
        detail = build_memory_detail(index, memory_id) if memory_id else None
        summary_text = (
            f"Opened Second Brain Explorer "
            f"({graph['counts']['nodes']} notes, {graph['counts']['edges']} links)."
        )
        return CallToolResult(
            content=[TextContent(type="text", text=summary_text)],
            structured_content={
                "graph": graph,
                "selected_id": detail["id"] if detail else None,
                "selected_memory": detail,
                "project": project,
                "include_inactive": include_inactive,
            },
        )

    @mcp.tool(
        name="app_get_graph",
        description=(
            "App-only read tool used by the Explorer UI to fetch non-private graph nodes, edges, and optional search matches."
        ),
        annotations=ToolAnnotations(
            title="App Get Graph",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        meta={"ui": {"visibility": ["app"]}},
    )
    def app_get_graph(
        project: Annotated[
            str | None,
            Field(description="Optional project name filter (null returns all projects)."),
        ] = None,
        include_inactive: Annotated[
            bool,
            Field(description="Include superseded and archived memories (default False)."),
        ] = False,
        query: Annotated[
            str | None,
            Field(description="Optional search query to compute matching node IDs for UI highlighting."),
        ] = None,
    ) -> dict[str, Any]:
        """App-only tool for Explorer UI graph refresh and search."""
        proj = (project or "").strip() or None
        payload = index.get_graph(project=proj, include_inactive=include_inactive)
        q = (query or "").strip()
        if q:
            hits = index.recall(
                query=q,
                project=proj,
                include_superseded=include_inactive,
                limit=50,
            )
            payload["matched_ids"] = [h.id for h in hits]
        return payload

    @mcp.tool(
        name="app_read_memory",
        description=(
            "App-only read tool used by the Explorer UI to inspect a single non-private memory and its 1-hop connections."
        ),
        annotations=ToolAnnotations(
            title="App Read Memory",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
        meta={"ui": {"visibility": ["app"]}},
    )
    def app_read_memory(
        memory_id: Annotated[
            str,
            Field(description="Unique ID of the non-private memory to load for the detail drawer."),
        ],
    ) -> dict[str, Any]:
        """App-only tool for Explorer UI note detail inspection."""
        detail = build_memory_detail(index, memory_id)
        if detail is None:
            return {"error": f"Memory not found: {memory_id}"}
        return detail

    # Register bundled skills as MCP Resources (plus dynamic template for newly added skills)
    for skill in skills:

        def _make_skill_reader(skill_name: str):
            def _read_skill() -> str:
                for doc in load_skills(settings.skills_dir):
                    if doc.name == skill_name:
                        return doc.content
                return f"Skill '{skill_name}' not found."

            return _read_skill

        mcp.resource(
            skill.uri,
            name=f"skill-{skill.name}",
            description=skill.description,
            mime_type="text/markdown",
        )(_make_skill_reader(skill.name))

    @mcp.resource(
        "skill://second-brain/{skill_name}/SKILL.md",
        name="dynamic-skill",
        description="Read any skill document from the server skills/ directory",
        mime_type="text/markdown",
    )
    def read_dynamic_skill(skill_name: str) -> str:
        for doc in load_skills(settings.skills_dir):
            if doc.name == skill_name:
                return doc.content
        return f"Skill '{skill_name}' not found."

    @mcp.resource(
        "brain://memory/{memory_id}",
        name="brain-memory",
        description="Read a specific memory Markdown document by ID",
        mime_type="text/markdown",
    )
    def read_memory_resource(memory_id: str) -> str:
        rec = index.read_memory(memory_id)
        if rec is None or rec.visibility == "private":
            return f"Memory '{memory_id}' not found."
        return f"# {rec.title}\n\n{rec.body}"

    for prompt_name in ("memory-workflow", "session-distill"):
        if prompt_name in skills_by_name:
            skill_doc = skills_by_name[prompt_name]

            def _make_prompt(doc_content: str):
                def _prompt() -> str:
                    return doc_content

                return _prompt

            mcp.prompt(name=prompt_name, description=skill_doc.description)(
                _make_prompt(skill_doc.content)
            )

    return mcp, index


class BearerHealthASGI:
    """ASGI wrapper adding unauthenticated /health and Bearer token auth for /mcp."""

    def __init__(self, inner_app: Any, settings: Settings, index: MemoryIndex) -> None:
        self.inner_app = inner_app
        self.settings = settings
        self.index = index

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.inner_app(scope, receive, send)
            return

        path = scope.get("path", "")
        method = scope.get("method", "GET").upper()

        if path == "/health" and method == "GET":
            st = self.index.stats()
            skills_count = len(load_skills(self.settings.skills_dir))
            resp = JSONResponse(
                {
                    "status": "ok",
                    "service": "second-brain-mcp",
                    "memories": st["active"],
                    "total_memories": st["total"],
                    "skills": skills_count,
                    "embedding_provider": self.settings.embedding_provider,
                }
            )
            await resp(scope, receive, send)
            return

        if self.settings.auth_token:
            headers = {k.lower(): v for k, v in scope.get("headers", [])}
            auth_raw = headers.get(b"authorization", b"").decode("latin-1").strip()
            expected = f"Bearer {self.settings.auth_token}"
            if not hmac.compare_digest(auth_raw, expected):
                resp = JSONResponse({"error": "Unauthorized"}, status_code=401)
                await resp(scope, receive, send)
                return

        await self.inner_app(scope, receive, send)


def create_asgi_app(settings: Settings) -> tuple[BearerHealthASGI, MCPServer, MemoryIndex]:
    """Create the full ASGI app ready for uvicorn or httpx.ASGITransport testing."""
    mcp, index = create_mcp_server(settings)
    is_loopback = settings.host in ("127.0.0.1", "localhost", "::1")
    if is_loopback:
        transport_sec = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*", "testserver", "testserver:*"],
            allowed_origins=["http://127.0.0.1:*", "http://localhost:*", "http://[::1]:*"],
        )
    else:
        transport_sec = TransportSecuritySettings(enable_dns_rebinding_protection=False)

    inner = mcp.streamable_http_app(
        streamable_http_path="/mcp",
        transport_security=transport_sec,
        host=settings.host,
    )
    app = BearerHealthASGI(inner_app=inner, settings=settings, index=index)
    return app, mcp, index
