"""Streamable HTTP & stdio MCP server with Bearer/Tailscale auth, REST API, tools, resources, and prompts."""

from __future__ import annotations

import base64
import hmac
import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import parse_qs

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import Field
from starlette.responses import HTMLResponse, JSONResponse

from .config import Settings
from .embeddings import build_embedder
from .index import MemoryIndex
from .ingest import ingest_source as run_ingest_source
from .llm import build_llm_client
from .models import VALID_MEMORY_TYPES, MemoryType, Visibility
from .security import detect_secret, validate_memory_input
from .skills_extension import SkillsExtension
from .skills_loader import load_skills
from .sleep_engine import approve_proposal, list_proposals, reject_proposal
from .vault import MarkdownVault
from .web_ui import EXPLORER_URI, build_memory_detail, load_explorer_html

SERVER_INSTRUCTIONS = """\
You are connected to the user's central Second Brain (Markdown + FTS5 + Hybrid Semantic + Graph).
1. At the start of a project task, call `get_project_context(project)` or `recall(query, project)`.
2. Use `list_memories(project, memory_type, since, until)` to browse recent memories or all preferences.
3. Call `read_memory(memory_id)` or `read_memories(memory_ids)` to inspect full details of relevant hits; use `timeline(...)` for chronological context and `traverse_graph(...)` for multi-hop connections.
4. Keep every note short and atomic (10-30 lines). Never dump raw logs, full source files, or chat transcripts.
5. Save important architectural decisions, non-obvious bugfixes, reusable patterns/specs/workflows (`pattern`), and user preferences with `remember(...)`.
   Use consistent lowercase English kebab-case `tags` alongside 5-8 bilingual `keywords` (in the user's language + English synonyms) so searches work seamlessly across languages.
6. Set `allow_cloud=False` for sensitive local-only notes (home server IPs, private job trackers) that local agents may read but cloud LLMs/embeddings must never see.
7. Use `update_memory(memory_id, ...)` to refine/append/reclassify an existing note, `supersede_memory(old_id, ...)` when a decision changes, `merge_memories(...)` to consolidate duplicates, and `handoff_session(...)` when wrapping up a Git branch session.
8. Never store secrets, passwords, API keys, or tokens.
9. For full playbooks, read MCP resources under `skill://second-brain/<name>/SKILL.md`.\
"""


def _compact_dict(data: dict[str, Any]) -> dict[str, Any]:
    """Drop None and empty list fields to save context tokens without losing info."""
    return {k: v for k, v in data.items() if v is not None and v != []}


def create_mcp_server(settings: Settings) -> tuple[MCPServer, MemoryIndex]:
    """Build and configure the MCPServer instance and its backing MemoryIndex."""
    vault = MarkdownVault(settings.vault_dir)
    embedder = build_embedder(
        settings.embedding_provider,
        settings.embedding_model,
        api_key=settings.gemini_api_key,
        output_dimensionality=settings.embedding_dims,
        ollama_base_url=settings.ollama_base_url,
    )
    llm = build_llm_client(settings)
    index = MemoryIndex(
        vault=vault,
        db_path=settings.db_path,
        min_score=settings.min_score,
        embedder=embedder,
        llm=llm,
        sync_cooldown_sec=1.5,
    )
    index.sync_vault()

    skills = load_skills(settings.skills_dir)
    skills_by_name = {s.name: s for s in skills}

    mcp = MCPServer(
        name="second-brain",
        instructions=SERVER_INSTRUCTIONS,
        version="0.4.0",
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
            Field(description="Project or repository name (case-insensitive) to load active context for (required)."),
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

        Use at the start of a project task instead of recall or list_memories; private, archived, and expired notes are excluded, and `omitted` reports trimmed items.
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
                description="Optional case-insensitive project scope; boosts matching project notes while still allowing global memories (null searches all)."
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
        since: Annotated[
            str | None,
            Field(description="Optional ISO date/timestamp lower bound on updated_at (e.g. '2026-12-01')."),
        ] = None,
        until: Annotated[
            str | None,
            Field(description="Optional ISO date/timestamp upper bound on updated_at (e.g. '2026-12-31')."),
        ] = None,
        as_of: Annotated[
            str | None,
            Field(description="Optional bi-temporal point-in-time ISO date/timestamp to query memories valid at that historical time."),
        ] = None,
        deep: Annotated[
            bool,
            Field(description="Enable optional LLM bilingual query expansion and reranking for complex conceptual queries (default False)."),
        ] = False,
        limit: Annotated[
            int,
            Field(description="Maximum ranked results to return (clamped 1-20, default 5)."),
        ] = 5,
    ) -> dict[str, Any]:
        """Search active, non-private memories using 4-way hybrid RRF (BM25 + optional semantic embeddings + graph + salience) and temporal filtering.

        Use for topic/question lookup instead of list_memories (unfiltered chronological browse) or get_project_context (full project brief); returns summaries only, so follow with read_memory or read_memories for full content.
        """
        if memory_type and memory_type not in VALID_MEMORY_TYPES:
            return {"error": f"Invalid memory_type '{memory_type}'. Valid: {', '.join(VALID_MEMORY_TYPES)}"}
        results = index.recall(
            query=query,
            project=project,
            memory_type=memory_type,
            tags=tags,
            since=since,
            until=until,
            as_of=as_of,
            deep=deep,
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

        Use after recall, list_memories, or get_project_context to inspect full details; returns `found: false` for missing or private memories without modifying vault files.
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
                "allow_cloud": rec.allow_cloud,
                "valid_from": rec.valid_from or None,
                "valid_until": rec.valid_until or None,
                "expires_at": rec.expires_at or None,
                "access_count": rec.access_count,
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
            title="Read Memories (Batch)",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def read_memories(
        memory_ids: Annotated[
            list[str],
            Field(description="List of up to 20 non-private memory IDs to fetch together in a single round-trip."),
        ],
        max_chars_each: Annotated[
            int,
            Field(description="Maximum body characters per memory item (clamped 200-50000, default 4000)."),
        ] = 4000,
    ) -> dict[str, Any]:
        """Batch-read multiple non-private memories in a single token-budgeted call for 3-layer progressive disclosure.

        Use after recall or timeline when you need full details for 2+ related memories without issuing separate read_memory calls.
        """
        items = index.read_memories(memory_ids, max_chars_each=max_chars_each)
        return {"count": len(items), "memories": items}

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Memory Timeline",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def timeline(
        anchor_id: Annotated[
            str | None,
            Field(description="Optional anchor memory ID to center the chronological window around (null uses current UTC time)."),
        ] = None,
        project: Annotated[
            str | None,
            Field(description="Optional case-insensitive project scope filter (inherits anchor project if omitted)."),
        ] = None,
        window_days: Annotated[
            int,
            Field(description="Number of days before and after the anchor timestamp to include (clamped 1-365, default 14)."),
        ] = 14,
        limit: Annotated[
            int,
            Field(description="Maximum chronological entries to return (clamped 1-50, default 20)."),
        ] = 20,
    ) -> dict[str, Any]:
        """Inspect a chronological window of memories around an anchor memory or recent project activity (layer 2 of progressive disclosure).

        Use between recall and read_memories to understand the sequence of decisions, bugfixes, and events over time.
        """
        return index.timeline(
            anchor_id=anchor_id,
            project=project,
            window_days=window_days,
            limit=limit,
        )

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Traverse Knowledge Graph",
            read_only_hint=True,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        )
    )
    def traverse_graph(
        memory_id: Annotated[
            str,
            Field(description="Starting root memory ID to expand outward from (non-private)."),
        ],
        depth: Annotated[
            int,
            Field(description="Maximum hop distance from the root memory (clamped 1-3, default 2)."),
        ] = 2,
        relation_types: Annotated[
            list[str] | None,
            Field(description="Optional list of relation types to follow (e.g. ['depends_on', 'fixes', 'part_of']); null follows all."),
        ] = None,
        include_inactive: Annotated[
            bool,
            Field(description="Include superseded or archived connected nodes in traversal (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Perform multi-hop (depth 1-3) BFS graph traversal starting from a memory ID with optional typed-edge filtering.

        Use when investigating causal chains, dependency neighborhoods, or multi-hop relationships across linked memories.
        """
        return index.traverse_graph(
            memory_id=memory_id,
            depth=depth,
            relation_types=relation_types,
            include_inactive=include_inactive,
        )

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
        allow_cloud: Annotated[
            bool,
            Field(description="Allow this note to be sent to optional cloud embedding/LLM providers; set False for sensitive local-only notes (default True)."),
        ] = True,
        valid_from: Annotated[
            str,
            Field(description="Optional bi-temporal ISO date/timestamp when this fact became valid (default '')."),
        ] = "",
        valid_until: Annotated[
            str,
            Field(description="Optional bi-temporal ISO date/timestamp when this fact stopped being valid (default '')."),
        ] = "",
        expires_at: Annotated[
            str,
            Field(description="Optional ISO TTL expiration timestamp after which the note is hidden from active recall (default '')."),
        ] = "",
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
            allow_cloud=allow_cloud,
            valid_from=valid_from,
            valid_until=valid_until,
            expires_at=expires_at,
        )
        return {
            "saved": True,
            "id": rec.id,
            "type": rec.memory_type,
            "project": rec.project,
            "allow_cloud": rec.allow_cloud,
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
            Field(description="Optional case-insensitive project name filter (null lists across all projects and global notes)."),
        ] = None,
        memory_type: Annotated[
            str | None,
            Field(description="Optional type filter: decision, bugfix, pattern, preference, project, or note (null lists all types)."),
        ] = None,
        since: Annotated[
            str | None,
            Field(description="Optional ISO date/timestamp lower bound on updated_at (e.g. '2026-12-01')."),
        ] = None,
        until: Annotated[
            str | None,
            Field(description="Optional ISO date/timestamp upper bound on updated_at (e.g. '2026-12-31')."),
        ] = None,
        limit: Annotated[
            int,
            Field(description="Maximum recent active memories to return, ordered newest first (clamped 1-50, default 20)."),
        ] = 20,
    ) -> dict[str, Any]:
        """List recent active, non-private memories sorted by last updated time, optionally filtered by project, type, or date range.

        Use for browsing recent notes or enumerating preferences when you have no search query; use recall for keyword search or get_project_context for a project brief.
        """
        if memory_type and memory_type not in VALID_MEMORY_TYPES:
            return {"error": f"Invalid memory_type '{memory_type}'. Valid: {', '.join(VALID_MEMORY_TYPES)}"}
        items = index.list_memories(
            project=project,
            memory_type=memory_type,
            since=since,
            until=until,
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
        allow_cloud: Annotated[
            bool | None,
            Field(description="Optional update to cloud LLM/embedding eligibility (False keeps note strictly local; null preserves existing)."),
        ] = None,
        valid_from: Annotated[
            str | None,
            Field(description="Optional replacement bi-temporal valid_from ISO timestamp (null preserves existing)."),
        ] = None,
        valid_until: Annotated[
            str | None,
            Field(description="Optional replacement bi-temporal valid_until ISO timestamp (null preserves existing)."),
        ] = None,
        expires_at: Annotated[
            str | None,
            Field(description="Optional replacement TTL expires_at ISO timestamp (null preserves existing)."),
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

        existing = index.read_memory(memory_id, record_access=False)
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
                allow_cloud=allow_cloud,
                valid_from=valid_from,
                valid_until=valid_until,
                expires_at=expires_at,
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
        existing = index.read_memory(old_id, record_access=False)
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
            title="Merge Memories",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def merge_memories(
        source_ids: Annotated[
            list[str],
            Field(description="List of 2 or more non-private memory IDs to consolidate into a single canonical memory."),
        ],
        title: Annotated[
            str,
            Field(description="Canonical title for the consolidated memory (max 500 chars)."),
        ],
        content: Annotated[
            str,
            Field(description="Consolidated atomic Markdown body combining the source memories (secrets are rejected)."),
        ],
        summary: Annotated[
            str,
            Field(description="Optional 1-2 sentence summary for the consolidated memory."),
        ] = "",
        project: Annotated[
            str | None,
            Field(description="Optional target project scope (inherits first source memory's project if null)."),
        ] = None,
    ) -> dict[str, Any]:
        """Atomically merge 2+ overlapping or duplicate memories into one canonical memory, redirecting inbound links and archiving sources.

        Use to act on `brain_health` duplicate findings or consolidation proposals without losing graph links or history.
        """
        size_err = validate_memory_input(title=title, content=content, summary=summary)
        if size_err:
            return {"merged": False, "error": size_err}
        secret_kind = detect_secret(title, summary, content)
        if secret_kind:
            return {"merged": False, "error": f"Refused to merge: detected potential {secret_kind}."}
        try:
            return index.merge_memories(
                source_ids=source_ids,
                title=title,
                content=content,
                summary=summary,
                project=project,
            )
        except ValueError as exc:
            return {"merged": False, "error": str(exc)}

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Session Handoff (Branch-Aware)",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def handoff_session(
        project: Annotated[
            str,
            Field(description="Project or repository name for this branch handoff (required)."),
        ],
        branch: Annotated[
            str,
            Field(description="Active Git branch name (e.g. 'feat/hybrid-search' or 'main')."),
        ],
        summary: Annotated[
            str,
            Field(description="Concise 1-3 sentence summary of current progress and working state."),
        ],
        decisions: Annotated[
            list[str] | None,
            Field(description="Optional list of key decisions made during this session."),
        ] = None,
        blockers: Annotated[
            list[str] | None,
            Field(description="Optional list of active blockers or open questions."),
        ] = None,
        abandoned_paths: Annotated[
            list[str] | None,
            Field(description="Optional list of tried-and-abandoned approaches so the next session avoids repeating them."),
        ] = None,
        next_steps: Annotated[
            list[str] | None,
            Field(description="Optional ordered list of immediate next steps for resuming work."),
        ] = None,
        ttl_days: Annotated[
            int,
            Field(description="Auto-expiration TTL in days for this handoff note (clamped 1-180, default 30)."),
        ] = 30,
    ) -> dict[str, Any]:
        """Save or update a Git branch-aware session handoff note (decisions, blockers, abandoned paths, next steps) with automatic TTL.

        Use when wrapping up a coding session or switching devices so the next session resumes seamlessly without losing reasoning traces.
        """
        joined = " ".join([summary, *(decisions or []), *(blockers or []), *(abandoned_paths or []), *(next_steps or [])])
        secret_kind = detect_secret(joined)
        if secret_kind:
            return {"saved": False, "error": f"Refused to save handoff: detected potential {secret_kind}."}
        rec = index.handoff_session(
            project=project,
            branch=branch,
            summary=summary,
            decisions=decisions,
            blockers=blockers,
            abandoned_paths=abandoned_paths,
            next_steps=next_steps,
            ttl_days=max(1, min(ttl_days, 180)),
        )
        return {"saved": True, "id": rec.id, "project": rec.project, "expires_at": rec.expires_at}

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Ingest Raw Source (LLM Wiki)",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def ingest_source(
        source: Annotated[
            str,
            Field(description="Local file path (.md, .txt, .pdf, .png, .mp3) or http(s) URL to compile into atomic memories."),
        ],
        project: Annotated[
            str | None,
            Field(description="Optional target project scope for compiled memories (null saves as global)."),
        ] = None,
        store_raw: Annotated[
            bool,
            Field(description="Copy raw local source file into vault/.raw/ or BRAIN_RAW_DIR (default False)."),
        ] = False,
        dry_run: Annotated[
            bool,
            Field(description="Preview compiled atomic memories without writing them to the vault (default False)."),
        ] = False,
    ) -> dict[str, Any]:
        """Compile a raw file or URL into 1-3 atomic Markdown memories with tags, bilingual keywords, provenance, and graph links.

        Implements the Karpathy LLM Wiki ingest pattern using the configured LLM provider (or deterministic fallback when zero-API-key).
        """
        raw_dir = Path(settings.raw_dir).expanduser().resolve() if settings.raw_dir else None
        try:
            return run_ingest_source(
                index,
                llm,
                source=source,
                project=project,
                store_raw=store_raw,
                raw_dir=raw_dir,
                dry_run=dry_run,
            )
        except Exception as exc:
            return {"compiled_count": 0, "error": str(exc)}

    @mcp.tool(
        annotations=ToolAnnotations(
            title="Manage Sleep Proposals",
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=False,
        )
    )
    def manage_proposals(
        action: Annotated[
            str,
            Field(description="Action to perform on Sleep-Time Compute proposals: 'list', 'approve', or 'reject'."),
        ] = "list",
        proposal_id: Annotated[
            str | None,
            Field(description="Proposal ID (e.g. 'prop-link-...') required when action is 'approve' or 'reject'."),
        ] = None,
    ) -> dict[str, Any]:
        """List, approve, or reject human-in-the-loop consolidation proposals generated by `brain sleep` or `brain harvest-git`.

        Ensures automated background consolidation never overwrites vault notes without explicit user or agent approval.
        """
        act = action.strip().lower()
        if act == "list":
            items = list_proposals(index.vault.vault_dir, status="pending")
            return {"count": len(items), "proposals": items}
        if act == "approve":
            if not proposal_id:
                return {"applied": False, "error": "proposal_id is required for approve."}
            return approve_proposal(index, proposal_id.strip())
        if act == "reject":
            if not proposal_id:
                return {"rejected": False, "error": "proposal_id is required for reject."}
            return reject_proposal(index.vault.vault_dir, proposal_id.strip())
        return {"error": f"Invalid action '{action}'. Supported: list, approve, reject."}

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
        existing = index.read_memory(memory_id, record_access=False)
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
        existing = index.read_memory(memory_id, record_access=False)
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

    @mcp.resource(
        "brain://projects",
        name="brain-projects",
        description="List all projects and active memory counts in the Second Brain vault",
        mime_type="application/json",
    )
    def read_projects_resource() -> str:
        return json.dumps(index.list_projects(), indent=2, ensure_ascii=False)

    @mcp.resource(
        "brain://preferences",
        name="brain-preferences",
        description="List all active global and project user preferences",
        mime_type="application/json",
    )
    def read_preferences_resource() -> str:
        prefs = index.list_memories(memory_type="preference", limit=50)
        return json.dumps([asdict(p) for p in prefs], indent=2, ensure_ascii=False)

    @mcp.resource(
        "brain://project/{project}/context",
        name="brain-project-context",
        description="Load active project context summaries and global preferences for a given project",
        mime_type="application/json",
    )
    def read_project_context_resource(project: str) -> str:
        items = index.get_project_context(project=project, limit=20)
        return json.dumps([asdict(i) for i in items], indent=2, ensure_ascii=False)

    @mcp.resource(
        "brain://proposals",
        name="brain-proposals",
        description="List pending Sleep-Time Compute consolidation proposals awaiting approval",
        mime_type="application/json",
    )
    def read_proposals_resource() -> str:
        return json.dumps(list_proposals(index.vault.vault_dir, status="pending"), indent=2, ensure_ascii=False)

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


async def _read_body_json(receive: Any) -> dict[str, Any]:
    chunks: list[bytes] = []
    total = 0
    while True:
        event = await receive()
        body = event.get("body", b"")
        if body:
            total += len(body)
            if total > 15_000_000:
                raise ValueError("Request body too large (max 15 MB).")
            chunks.append(body)
        if not event.get("more_body", False):
            break
    raw = b"".join(chunks).decode("utf-8").strip()
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("Expected JSON object body.")
    return parsed


class BearerHealthASGI:
    """ASGI wrapper adding /health, Bearer/Tailscale auth, lightweight REST API, and Explorer UI."""

    def __init__(self, inner_app: Any, settings: Settings, index: MemoryIndex) -> None:
        self.inner_app = inner_app
        self.settings = settings
        self.index = index
        self.llm = build_llm_client(settings)

    def _is_authorized(self, scope: dict[str, Any]) -> bool:
        if not self.settings.auth_token:
            return True
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        if self.settings.trust_tailscale_header and headers.get(b"x-tailscale-user", b"").strip():
            return True
        auth_raw = headers.get(b"authorization", b"").decode("latin-1").strip()
        expected = f"Bearer {self.settings.auth_token}"
        return hmac.compare_digest(auth_raw, expected)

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
                    "version": "0.4.0",
                    "memories": st["active"],
                    "total_memories": st["total"],
                    "skills": skills_count,
                    "embedding_provider": self.settings.embedding_provider,
                    "llm_provider": self.settings.llm_provider,
                }
            )
            await resp(scope, receive, send)
            return

        if not self._is_authorized(scope):
            resp = JSONResponse({"error": "Unauthorized"}, status_code=401)
            await resp(scope, receive, send)
            return

        # Explorer UI root (for remote https://brain.home over Tailscale)
        if path == "/" and method == "GET":
            await HTMLResponse(load_explorer_html())(scope, receive, send)
            return

        # Lightweight REST API (Hermes Agent, iOS Shortcuts, home-files, Explorer UI)
        if path.startswith("/api/"):
            resp = await self._handle_rest(path, method, scope, receive)
            await resp(scope, receive, send)
            return

        await self.inner_app(scope, receive, send)

    async def _handle_rest(
        self,
        path: str,
        method: str,
        scope: dict[str, Any],
        receive: Any,
    ) -> JSONResponse:
        qs = parse_qs(scope.get("query_string", b"").decode("utf-8"))

        def qget(name: str, default: str = "") -> str:
            vals = qs.get(name)
            return vals[0].strip() if vals else default

        if path == "/api/health" and method == "GET":
            return JSONResponse(self.index.brain_health())

        if path == "/api/graph" and method == "GET":
            project = qget("project") or None
            include_inactive = qget("include_inactive").lower() in ("1", "true", "yes")
            query = qget("query")
            payload = self.index.get_graph(project=project, include_inactive=include_inactive)
            if query:
                hits = self.index.recall(query=query, project=project, include_superseded=include_inactive, limit=50)
                payload["matched_ids"] = [h.id for h in hits]
            return JSONResponse(payload)

        if path == "/api/recall" and method == "GET":
            query = qget("q") or qget("query")
            if not query:
                return JSONResponse({"error": "Missing query parameter 'q'."}, status_code=400)
            limit = max(1, min(int(qget("limit", "5") or "5"), 20))
            hits = self.index.recall(
                query=query,
                project=qget("project") or None,
                memory_type=qget("memory_type") or None,
                since=qget("since") or None,
                until=qget("until") or None,
                as_of=qget("as_of") or None,
                deep=qget("deep").lower() in ("1", "true", "yes"),
                limit=limit,
            )
            return JSONResponse(
                {
                    "query": query,
                    "count": len(hits),
                    "results": [_compact_dict(asdict(h)) for h in hits],
                }
            )

        if path == "/api/remember" and method == "POST":
            try:
                body = await _read_body_json(receive)
            except Exception as exc:
                return JSONResponse({"saved": False, "error": str(exc)}, status_code=400)
            title = str(body.get("title") or "").strip()
            content = str(body.get("content") or "").strip()
            summary = str(body.get("summary") or "").strip()
            if not title or not content:
                return JSONResponse({"saved": False, "error": "title and content are required."}, status_code=400)
            size_err = validate_memory_input(title=title, content=content, summary=summary)
            if size_err:
                return JSONResponse({"saved": False, "error": size_err}, status_code=400)
            secret_kind = detect_secret(title, summary, content)
            if secret_kind:
                return JSONResponse({"saved": False, "error": f"Secret rejected ({secret_kind})."}, status_code=400)
            raw_type = str(body.get("memory_type") or "note").strip().lower()
            mtype: MemoryType = raw_type if raw_type in VALID_MEMORY_TYPES else "note"  # type: ignore[assignment]
            rec = self.index.remember(
                title=title,
                content=content,
                memory_type=mtype,
                summary=summary,
                project=body.get("project"),
                tags=body.get("tags"),
                keywords=body.get("keywords"),
                links=body.get("links"),
                relations=body.get("relations"),
                source_refs=body.get("source_refs"),
                allow_cloud=bool(body.get("allow_cloud", True)),
            )
            return JSONResponse({"saved": True, "id": rec.id, "type": rec.memory_type}, status_code=201)

        if path == "/api/capture" and method == "POST":
            try:
                body = await _read_body_json(receive)
            except Exception as exc:
                return JSONResponse({"captured": False, "error": str(exc)}, status_code=400)
            raw_text = str(body.get("text") or "").strip()
            b64_data = str(body.get("base64_data") or "").strip()
            mime_type = str(body.get("mime_type") or "").strip()
            raw_bytes = base64.b64decode(b64_data) if (b64_data and mime_type) else None
            if not raw_text and raw_bytes is None:
                return JSONResponse({"captured": False, "error": "Provide 'text' or 'base64_data'+'mime_type'."}, status_code=400)
            res = run_ingest_source(
                self.index,
                self.llm,
                source=str(body.get("source") or "mobile-capture"),
                raw_text=raw_text,
                raw_bytes=raw_bytes,
                mime_type=mime_type,
                project=body.get("project"),
                allow_cloud=bool(body.get("allow_cloud", True)),
            )
            return JSONResponse({"captured": True, **res}, status_code=201)

        if path.startswith("/api/memory/") and method == "GET":
            memory_id = path[len("/api/memory/") :].strip("/")
            detail = build_memory_detail(self.index, memory_id)
            if detail is None:
                return JSONResponse({"error": "Memory not found"}, status_code=404)
            return JSONResponse(detail)

        if path == "/api/proposals" and method == "GET":
            items = list_proposals(self.index.vault.vault_dir, status="pending")
            return JSONResponse({"count": len(items), "proposals": items})

        if path.startswith("/api/proposals/") and path.endswith("/approve") and method == "POST":
            prop_id = path[len("/api/proposals/") : -len("/approve")].strip("/")
            res = approve_proposal(self.index, prop_id)
            return JSONResponse(res, status_code=200 if res.get("applied") else 400)

        if path.startswith("/api/proposals/") and path.endswith("/reject") and method == "POST":
            prop_id = path[len("/api/proposals/") : -len("/reject")].strip("/")
            res = reject_proposal(self.index.vault.vault_dir, prop_id)
            return JSONResponse(res, status_code=200 if res.get("rejected") else 404)

        return JSONResponse({"error": f"Unknown REST route: {method} {path}"}, status_code=404)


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
