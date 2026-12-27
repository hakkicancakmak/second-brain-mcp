"""Shared Explorer UI asset loader and standalone Starlette web app (`brain ui`)."""

from __future__ import annotations

from importlib import resources
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from .index import MemoryIndex
from .sleep_engine import approve_proposal, list_proposals, reject_proposal

EXPLORER_URI = "ui://second-brain/explorer.html"


def load_explorer_html() -> str:
    """Load the self-contained single-file Explorer HTML from package assets."""
    return (
        resources.files("second_brain.assets")
        .joinpath("explorer.html")
        .read_text(encoding="utf-8")
    )


def build_memory_detail(index: MemoryIndex, memory_id: str) -> dict[str, Any] | None:
    """Return a non-private memory detail payload with clickable 1-hop related metadata."""
    rec = index.read_memory(memory_id, record_access=False)
    if rec is None or rec.visibility == "private":
        return None

    related_ids = list(index.get_related_ids(memory_id))
    if rec.supersedes and rec.supersedes not in related_ids:
        related_ids.append(rec.supersedes)

    rel_type_map = {r["target"]: r["type"] for r in rec.relations if r.get("target")}
    related: list[dict[str, Any]] = []
    for rid in related_ids:
        rel = index.read_memory(rid, record_access=False)
        if rel is None or rel.visibility == "private":
            continue
        related.append(
            {
                "id": rel.id,
                "title": rel.title,
                "memory_type": rel.memory_type,
                "status": rel.status,
                "relation_type": rel_type_map.get(rid, "supersedes" if rid == rec.supersedes else "link"),
            }
        )

    return {
        "id": rec.id,
        "title": rec.title,
        "memory_type": rec.memory_type,
        "project": rec.project,
        "status": rec.status,
        "allow_cloud": rec.allow_cloud,
        "valid_from": rec.valid_from,
        "valid_until": rec.valid_until,
        "expires_at": rec.expires_at,
        "access_count": rec.access_count,
        "last_accessed_at": rec.last_accessed_at,
        "summary": rec.summary,
        "tags": rec.tags,
        "keywords": rec.keywords,
        "links": rec.links,
        "relations": rec.relations,
        "source_refs": rec.source_refs,
        "supersedes": rec.supersedes,
        "created_at": rec.created_at,
        "updated_at": rec.updated_at,
        "body": rec.body,
        "related": related,
    }


def create_ui_app(index: MemoryIndex) -> Starlette:
    """Create the standalone loopback Starlette web app for `brain ui`."""

    async def home(_request: Request) -> HTMLResponse:
        return HTMLResponse(load_explorer_html())

    async def api_graph(request: Request) -> JSONResponse:
        params = request.query_params
        project = (params.get("project") or "").strip() or None
        include_raw = (params.get("include_inactive") or "").strip().lower()
        include_inactive = include_raw in ("1", "true", "yes")
        query = (params.get("query") or "").strip()

        payload = index.get_graph(project=project, include_inactive=include_inactive)
        if query:
            hits = index.recall(
                query=query,
                project=project,
                include_superseded=include_inactive,
                limit=50,
            )
            payload["matched_ids"] = [h.id for h in hits]
        return JSONResponse(payload)

    async def api_memory(request: Request) -> JSONResponse:
        memory_id = request.path_params["memory_id"]
        detail = build_memory_detail(index, memory_id)
        if detail is None:
            return JSONResponse({"error": "Memory not found"}, status_code=404)
        return JSONResponse(detail)

    async def api_archive_memory(request: Request) -> JSONResponse:
        memory_id = request.path_params["memory_id"]
        rec = index.read_memory(memory_id, record_access=False)
        if rec is None or rec.visibility == "private":
            return JSONResponse({"error": "Memory not found"}, status_code=404)
        archived = index.forget_memory(memory_id, reason="Archived via Explorer UI")
        return JSONResponse({"archived": True, "id": archived.id, "status": archived.status})

    async def api_restore_memory(request: Request) -> JSONResponse:
        memory_id = request.path_params["memory_id"]
        rec = index.read_memory(memory_id, record_access=False)
        if rec is None or rec.visibility == "private":
            return JSONResponse({"error": "Memory not found"}, status_code=404)
        restored, already = index.restore_memory(memory_id)
        return JSONResponse({"restored": True, "id": restored.id, "status": restored.status, "already_active": already})

    async def api_proposals(_request: Request) -> JSONResponse:
        items = list_proposals(index.vault.vault_dir, status="pending")
        return JSONResponse({"count": len(items), "proposals": items})

    async def api_approve_proposal(request: Request) -> JSONResponse:
        prop_id = request.path_params["proposal_id"]
        res = approve_proposal(index, prop_id)
        return JSONResponse(res, status_code=200 if res.get("applied") else 400)

    async def api_reject_proposal(request: Request) -> JSONResponse:
        prop_id = request.path_params["proposal_id"]
        res = reject_proposal(index.vault.vault_dir, prop_id)
        return JSONResponse(res, status_code=200 if res.get("rejected") else 404)

    return Starlette(
        routes=[
            Route("/", home, methods=["GET"]),
            Route("/api/graph", api_graph, methods=["GET"]),
            Route("/api/memory/{memory_id}", api_memory, methods=["GET"]),
            Route("/api/memory/{memory_id}/archive", api_archive_memory, methods=["POST"]),
            Route("/api/memory/{memory_id}/restore", api_restore_memory, methods=["POST"]),
            Route("/api/proposals", api_proposals, methods=["GET"]),
            Route("/api/proposals/{proposal_id}/approve", api_approve_proposal, methods=["POST"]),
            Route("/api/proposals/{proposal_id}/reject", api_reject_proposal, methods=["POST"]),
        ]
    )
