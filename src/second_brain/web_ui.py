"""Shared Explorer UI asset loader and standalone Starlette web app (`brain ui`)."""

from __future__ import annotations

from importlib import resources
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route

from .index import MemoryIndex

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
    rec = index.read_memory(memory_id)
    if rec is None or rec.visibility == "private":
        return None

    related_ids = list(index.get_related_ids(memory_id))
    if rec.supersedes and rec.supersedes not in related_ids:
        related_ids.append(rec.supersedes)

    related: list[dict[str, Any]] = []
    for rid in related_ids:
        rel = index.read_memory(rid)
        if rel is None or rel.visibility == "private":
            continue
        related.append(
            {
                "id": rel.id,
                "title": rel.title,
                "memory_type": rel.memory_type,
                "status": rel.status,
            }
        )

    return {
        "id": rec.id,
        "title": rec.title,
        "memory_type": rec.memory_type,
        "project": rec.project,
        "status": rec.status,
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

    return Starlette(
        routes=[
            Route("/", home, methods=["GET"]),
            Route("/api/graph", api_graph, methods=["GET"]),
            Route("/api/memory/{memory_id}", api_memory, methods=["GET"]),
        ]
    )
