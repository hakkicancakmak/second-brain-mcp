"""CLI entrypoint for Second Brain MCP (`brain serve|reindex|search|doctor|sleep|ingest|harvest-git|hook|...`)."""

from __future__ import annotations

import argparse
import json
import os
import secrets
import sys
import threading
import webbrowser
from pathlib import Path
from typing import Any

import uvicorn

from .backup import init_vault_backup, run_vault_backup, sync_vault_git
from .config import Settings
from .connector import connect_ides
from .embeddings import build_embedder
from .index import MemoryIndex
from .ingest import harvest_git_memories, ingest_source
from .llm import build_llm_client
from .selftest import run_stdio_smoke_test
from .server import create_asgi_app
from .skills_loader import load_skills
from .sleep_engine import approve_proposal, list_proposals, reject_proposal, run_sleep_consolidation
from .transfer import export_memories, import_memories
from .vault import MarkdownVault
from .web_ui import create_ui_app


def _make_index(settings: Settings, *, with_embedder: bool = True, with_llm: bool = False) -> MemoryIndex:
    vault = MarkdownVault(settings.vault_dir)
    embedder = (
        build_embedder(
            settings.embedding_provider,
            settings.embedding_model,
            api_key=settings.gemini_api_key,
            output_dimensionality=settings.embedding_dims,
            ollama_base_url=settings.ollama_base_url,
        )
        if with_embedder
        else None
    )
    llm = build_llm_client(settings) if with_llm else None
    return MemoryIndex(
        vault=vault,
        db_path=settings.db_path,
        min_score=settings.min_score,
        embedder=embedder,
        llm=llm,
    )


def _resolve_hook_project(stdin_payload: dict[str, Any], project_override: str | None) -> str | None:
    """Resolve active workspace/project name from hook stdin payload or explicit override."""
    if project_override and project_override.strip():
        return project_override.strip()
    ws_paths = stdin_payload.get("workspacePaths")
    if isinstance(ws_paths, list):
        for raw_wp in ws_paths:
            if isinstance(raw_wp, str) and raw_wp.strip():
                return Path(raw_wp.strip()).name
    cwd_raw = stdin_payload.get("cwd")
    if isinstance(cwd_raw, str) and cwd_raw.strip():
        p = Path(cwd_raw.strip())
        low = str(p).lower()
        if (
            p.name.lower() not in ("scratch", "temp", "tmp", "home", "users")
            and "antigravity\\brain" not in low
            and "antigravity/brain" not in low
        ):
            return p.name
    return None


def _run_hook(
    event: str,
    settings: Settings,
    *,
    project_override: str | None = None,
    fmt: str = "text",
) -> int:
    """Fast IDE lifecycle hook handler for Antigravity (protojson), Claude Code, and Cursor."""
    stdin_payload: dict[str, Any] = {}
    if not sys.stdin.isatty():
        try:
            raw_in = sys.stdin.read().strip()
            if raw_in.startswith("{"):
                parsed = json.loads(raw_in)
                if isinstance(parsed, dict):
                    stdin_payload = parsed
        except Exception:
            stdin_payload = {}

    proj = _resolve_hook_project(stdin_payload, project_override)
    idx = _make_index(settings, with_embedder=False, with_llm=False)
    try:
        idx.sync_vault()
        if event == "session-start":
            if proj:
                items = idx.get_project_context(project=proj, limit=8)
                lines = [f"[Second Brain — Active Context for '{proj}']"]
            else:
                items = idx.list_memories(memory_type="preference", limit=6)
                projs = idx.list_projects()[:8]
                proj_str = ", ".join(f"{p['project']} ({p['active_count']})" for p in projs)
                lines = [
                    "[Second Brain — Global Preferences & Known Projects]",
                    f"- Projects: {proj_str}" if proj_str else "- Projects: (none)",
                ]
            budget = 2400
            used = sum(len(l) for l in lines)
            for m in items:
                entry = f"- ({m.memory_type}) {m.id}: {m.summary[:180]}"
                if used + len(entry) > budget:
                    break
                lines.append(entry)
                used += len(entry)
            pending = list_proposals(settings.vault_dir, status="pending")
            if pending:
                lines.append(
                    f"- [sleep-proposals] {len(pending)} pending consolidation proposal(s). "
                    "Call `manage_proposals(action='list')` to review."
                )
            msg = "\n".join(lines)
        elif event == "pre-compact":
            target = proj or "current workspace"
            msg = (
                f"[Second Brain PreCompact] Before compacting context for '{target}', "
                "persist any unrecorded architectural decisions, bugfixes, or branch handoff state "
                "via `remember(...)` or `handoff_session(...)`."
            )
        elif event == "stop":
            target = proj or "current workspace"
            msg = (
                f"[Second Brain Stop] Session ending for '{target}'. If lasting decisions, bugfixes, "
                "or patterns emerged, distill them with `remember(...)` or `handoff_session(...)`."
            )
        else:
            print(f"Unknown hook event: {event}", file=sys.stderr)
            return 2

        if fmt == "antigravity":
            if event in ("session-start", "pre-compact"):
                out = {
                    "injectSteps": [
                        {
                            "systemMessage": {
                                "systemMessage": msg,
                            }
                        }
                    ]
                }
            else:
                # For Antigravity Stop hook, never block normal turn completion
                out = {"decision": "allow"}
            print(json.dumps(out, ensure_ascii=False))
        else:
            print(msg)
        return 0
    finally:
        idx.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="brain", description="Second Brain MCP server CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    serve_p = sub.add_parser("serve", help="Start the Streamable HTTP MCP server")
    serve_p.add_argument("--host", default=None, help="Bind host (overrides BRAIN_HOST)")
    serve_p.add_argument("--port", type=int, default=None, help="Bind port (overrides BRAIN_PORT)")
    serve_p.add_argument("--stdio", action="store_true", help="Run over stdio instead of HTTP")
    serve_p.add_argument(
        "--allow-insecure-no-auth",
        action="store_true",
        help="Allow binding HTTP to a non-loopback host without BRAIN_AUTH_TOKEN",
    )

    sub.add_parser("reindex", help="Rebuild/sync SQLite FTS5 + embedding index and checkpoint WAL")

    search_p = sub.add_parser("search", help="Test local recall query from CLI")
    search_p.add_argument("query", help="Search query")
    search_p.add_argument("--project", default=None, help="Optional project scope")
    search_p.add_argument("--since", default=None, help="ISO date lower bound")
    search_p.add_argument("--until", default=None, help="ISO date upper bound")
    search_p.add_argument("--as-of", default=None, help="Bi-temporal historical point-in-time ISO date")
    search_p.add_argument("--deep", action="store_true", help="Enable LLM query expansion + rerank")
    search_p.add_argument("--limit", type=int, default=5, help="Max results")

    doc_p = sub.add_parser("doctor", help="Check vault, SQLite FTS5, WAL, skills, and auth status")
    doc_p.add_argument(
        "--smoke",
        action="store_true",
        help="Run an isolated end-to-end stdio MCP round-trip test",
    )
    sub.add_parser("token", help="Generate a secure random Bearer token")

    conn_p = sub.add_parser(
        "connect",
        help="Connect IDEs (MCP + always-on global rules + optional lifecycle hooks)",
    )
    conn_p.add_argument("--mode", choices=["stdio", "http"], default="stdio", help="Transport mode")
    conn_p.add_argument("--url", default="", help="Remote MCP URL (required for --mode http)")
    conn_p.add_argument("--token", default="", help="Bearer token (required for --mode http)")
    conn_p.add_argument(
        "--ides",
        default="auto",
        help="Comma-separated IDEs: auto, all, antigravity, vscode, opencode, claude, cursor, windsurf, zed",
    )
    conn_p.add_argument("--dry-run", action="store_true", help="Preview changes without writing files")
    conn_p.add_argument("--no-rules", action="store_true", help="Skip always-on global rules")
    conn_p.add_argument("--no-skills", action="store_true", help="Skip local SKILL.md wrappers")
    conn_p.add_argument("--hooks", action="store_true", help="Install IDE lifecycle hooks (Claude Code / Cursor)")
    conn_p.add_argument(
        "--vault-dir",
        default="",
        help="Use a custom shared vault directory (OneDrive, Google Drive, iCloud, Syncthing); brain.db stays local",
    )

    hook_p = sub.add_parser("hook", help="Execute fast IDE lifecycle hook (session-start|pre-compact|stop)")
    hook_p.add_argument("event", choices=["session-start", "pre-compact", "stop"])
    hook_p.add_argument("--project", default=None, help="Override detected project name")
    hook_p.add_argument(
        "--format",
        choices=["text", "antigravity"],
        default="text",
        help="Output contract: 'text' (Claude Code / Cursor) or 'antigravity' (strict protojson injectSteps)",
    )
    hook_p.add_argument("--vault-dir", default="", help="Explicit vault directory path (for global hooks)")
    hook_p.add_argument("--db-path", default="", help="Explicit SQLite DB path (for global hooks)")

    sleep_p = sub.add_parser("sleep", help="Run Sleep-Time Compute consolidation and generate reviewable proposals")
    sleep_p.add_argument("--mode", choices=["flash", "smart", "batch"], default="flash", help="Execution mode")
    sleep_p.add_argument("--provider", default="", help="Override LLM provider (gemini|ollama|none|auto)")
    sleep_p.add_argument("--project", default=None, help="Optional single-project scope")
    sleep_p.add_argument("--dry-run", action="store_true", help="Preview proposals without writing files")
    sleep_p.add_argument("--notify", action="store_true", help="Send push notification via BRAIN_PUSH_NOTIFY_URL")

    prop_p = sub.add_parser("proposals", help="Manage Sleep-Time Compute & Git Harvest proposals")
    prop_p.add_argument("action", choices=["list", "approve", "reject"], default="list", nargs="?")
    prop_p.add_argument("proposal_id", nargs="?", default=None)

    ing_p = sub.add_parser("ingest", help="Compile a raw file (PDF/image/audio/md) or URL into atomic memories")
    ing_p.add_argument("source", help="Local file path or http(s) URL")
    ing_p.add_argument("--project", default=None, help="Target project scope")
    ing_p.add_argument("--provider", default="", help="Override LLM provider (gemini|ollama|none|auto)")
    ing_p.add_argument("--store-raw", action="store_true", help="Store raw file copy in vault/.raw/ or BRAIN_RAW_DIR")
    ing_p.add_argument("--local-only", action="store_true", help="Mark resulting notes allow_cloud=false")
    ing_p.add_argument("--dry-run", action="store_true", help="Preview compiled memories without saving")

    harv_p = sub.add_parser("harvest-git", help="Extract architectural decisions/bugfixes from Git history")
    harv_p.add_argument("repo", nargs="?", default=".", help="Git repository path (default: current directory)")
    harv_p.add_argument("--since", default="30 days ago", help="Git log --since window (default: '30 days ago')")
    harv_p.add_argument("--project", default=None, help="Override project name")
    harv_p.add_argument("--provider", default="", help="Override LLM provider (gemini|ollama|none|auto)")
    harv_p.add_argument("--apply", action="store_true", help="Save directly to vault instead of .proposals/")

    bak_p = sub.add_parser("backup", help="Commit and push private vault Markdown notes to Git")
    bak_p.add_argument(
        "--init",
        nargs="?",
        const="",
        default=None,
        metavar="REMOTE_URL",
        help="Initialize Git backup inside vault/ (optionally setting origin remote)",
    )
    bak_p.add_argument("--no-push", action="store_true", help="Commit locally without pushing")

    sync_p = sub.add_parser(
        "sync",
        help="Two-way Git sync (commit -> pull --rebase -> push -> reindex) for multi-device vaults",
    )
    sync_p.add_argument("--no-pull", action="store_true", help="Skip git pull --rebase")
    sync_p.add_argument("--no-push", action="store_true", help="Skip git push")

    prune_p = sub.add_parser(
        "prune",
        help="Move old archived/superseded notes into vault/.archive/ (dry-run by default)",
    )
    prune_p.add_argument(
        "--older-than",
        type=int,
        default=90,
        help="Prune inactive notes older than N days (default: 90)",
    )
    prune_p.add_argument(
        "--apply",
        action="store_true",
        help="Actually move matching files to vault/.archive/ (without this flag, only previews)",
    )

    ui_p = sub.add_parser(
        "ui",
        help="Launch the local browser Second Brain Explorer UI (loopback only)",
    )
    ui_p.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1)")
    ui_p.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ui_p.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")

    exp_p = sub.add_parser("export", help="Export non-private memories to JSONL, JSON, or NotebookLM Markdown bundle")
    exp_p.add_argument("--format", choices=["jsonl", "json", "notebooklm"], default="jsonl", help="Export format")
    exp_p.add_argument("--project", default=None, help="Optional project filter (great for NotebookLM bundles)")
    exp_p.add_argument("--output", default="", help="Output file path (prints to stdout if omitted)")
    exp_p.add_argument("--include-inactive", action="store_true", help="Include archived/superseded memories")

    imp_p = sub.add_parser(
        "import",
        help="Import memories from JSONL/JSON, @modelcontextprotocol/server-memory JSONL, or Markdown folder",
    )
    imp_p.add_argument("path", help="Source file or Markdown directory path")
    imp_p.add_argument(
        "--format",
        choices=["auto", "jsonl", "server-memory", "markdown"],
        default="auto",
        help="Source format (default: auto)",
    )
    imp_p.add_argument("--project", default=None, help="Default project scope for imported memories")

    args = parser.parse_args(argv)
    settings = Settings.from_env()

    if args.command == "token":
        print(secrets.token_hex(32))
        return 0

    if args.command == "hook":
        hook_settings = settings
        if args.vault_dir or args.db_path:
            hook_settings = Settings(
                vault_dir=Path(args.vault_dir).expanduser().resolve() if args.vault_dir else settings.vault_dir,
                db_path=Path(args.db_path).expanduser().resolve() if args.db_path else settings.db_path,
                skills_dir=settings.skills_dir,
                min_score=settings.min_score,
            )
        return _run_hook(
            args.event,
            hook_settings,
            project_override=args.project,
            fmt=args.format,
        )

    if args.command == "connect":
        if args.mode == "http" and (not args.url or not args.token):
            print("ERROR: --url and --token are required with --mode http", file=sys.stderr)
            return 2
        connect_settings = settings
        if args.vault_dir:
            custom_vault = Path(args.vault_dir).expanduser().resolve()
            if not args.dry_run:
                MarkdownVault(custom_vault).ensure_dirs()
            connect_settings = Settings(
                vault_dir=custom_vault,
                db_path=settings.db_path,
                skills_dir=settings.skills_dir,
                host=settings.host,
                port=settings.port,
                auth_token=settings.auth_token,
                embedding_provider=settings.embedding_provider,
                min_score=settings.min_score,
                backup_repo=settings.backup_repo,
            )
        ide_list = [i.strip() for i in args.ides.split(",") if i.strip()]
        actions = connect_ides(
            connect_settings,
            mode=args.mode,
            url=args.url,
            token=args.token,
            ides=ide_list,
            install_rules=not args.no_rules,
            install_skills=not args.no_skills,
            install_hooks=args.hooks,
            dry_run=args.dry_run,
        )
        for act in actions:
            print(f"- {act}")
        print("\nNext steps:")
        print("1. Open a NEW session in Antigravity / OpenCode (or Reload Window in VS Code).")
        print("2. In VS Code Chat, switch to Agent mode so MCP tools are active.")
        return 0

    if args.command == "sleep":
        index = _make_index(settings, with_embedder=True, with_llm=False)
        index.sync_vault()
        llm = build_llm_client(settings, provider_override=args.provider or "auto")
        res = run_sleep_consolidation(
            index,
            llm,
            project=args.project,
            mode=args.mode,
            dry_run=args.dry_run,
            notify_url=settings.push_notify_url if args.notify else "",
            notify_token=settings.push_notify_token,
        )
        index.close()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "proposals":
        if args.action == "list":
            items = list_proposals(settings.vault_dir, status="pending")
            print(json.dumps({"count": len(items), "proposals": items}, indent=2, ensure_ascii=False))
            return 0
        if not args.proposal_id:
            print("ERROR: proposal_id is required.", file=sys.stderr)
            return 2
        if args.action == "approve":
            index = _make_index(settings, with_embedder=True)
            res = approve_proposal(index, args.proposal_id)
            index.close()
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0 if res.get("applied") else 1
        res = reject_proposal(settings.vault_dir, args.proposal_id)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("rejected") else 1

    if args.command == "ingest":
        index = _make_index(settings, with_embedder=True)
        index.sync_vault()
        llm = build_llm_client(settings, provider_override=args.provider or "auto")
        raw_dir = Path(settings.raw_dir).expanduser().resolve() if settings.raw_dir else None
        res = ingest_source(
            index,
            llm,
            source=args.source,
            project=args.project,
            store_raw=args.store_raw,
            raw_dir=raw_dir,
            allow_cloud=not args.local_only,
            dry_run=args.dry_run,
        )
        index.close()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "harvest-git":
        index = _make_index(settings, with_embedder=False)
        index.sync_vault()
        llm = build_llm_client(settings, provider_override=args.provider or "auto")
        res = harvest_git_memories(
            index,
            llm,
            Path(args.repo),
            since=args.since,
            project=args.project,
            apply=args.apply,
        )
        index.close()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "backup":
        remote = args.init or settings.backup_repo
        if args.init is not None:
            info = init_vault_backup(settings.vault_dir, remote_url=remote)
            print(json.dumps(info, indent=2, ensure_ascii=False))
            return 0
        if settings.backup_repo and not (settings.vault_dir / ".git").exists():
            init_vault_backup(settings.vault_dir, remote_url=settings.backup_repo)
        res = run_vault_backup(settings.vault_dir, push=not args.no_push)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("status") in ("ok", "clean") else 1

    if args.command == "sync":
        if settings.backup_repo and not (settings.vault_dir / ".git").exists():
            init_vault_backup(settings.vault_dir, remote_url=settings.backup_repo)
        res = sync_vault_git(
            settings.vault_dir,
            pull=not args.no_pull,
            push=not args.no_push,
        )
        if res.get("status") in ("ok", "clean"):
            index = _make_index(settings, with_embedder=True)
            res["reindex"] = index.sync_vault()
            index.checkpoint()
            index.close()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("status") in ("ok", "clean") else 1

    if args.command == "prune":
        index = _make_index(settings, with_embedder=False)
        index.sync_vault()
        res = index.prune_inactive(older_than_days=args.older_than, dry_run=not args.apply)
        index.close()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "doctor":
        index = _make_index(settings, with_embedder=False)
        sync_info = index.sync_vault()
        skills = load_skills(settings.skills_dir)
        wal_path = Path(f"{settings.db_path}-wal")
        wal_bytes = wal_path.stat().st_size if wal_path.exists() else 0
        report = {
            "status": "ok",
            "vault_dir": str(settings.vault_dir),
            "db_path": str(settings.db_path),
            "wal_bytes": wal_bytes,
            "skills_dir": str(settings.skills_dir),
            "auth_token_configured": bool(settings.auth_token),
            "embedding_provider": settings.embedding_provider,
            "llm_provider": settings.llm_provider,
            "backup_repo_configured": bool(settings.backup_repo),
            "pending_proposals": len(list_proposals(settings.vault_dir, status="pending")),
            "memories": sync_info,
            "hygiene": index.hygiene_report(),
            "skills": [s.name for s in skills],
        }
        index.close()
        exit_code = 0
        if args.smoke:
            smoke = run_stdio_smoke_test(settings.skills_dir)
            report["smoke_test"] = smoke
            if not smoke.get("passed"):
                report["status"] = "failed"
                exit_code = 1
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return exit_code

    if args.command == "export":
        index = _make_index(settings, with_embedder=False)
        index.sync_vault()
        out_path = Path(args.output).expanduser().resolve() if args.output else None
        res = export_memories(
            index,
            output_path=out_path,
            fmt=args.format,
            project=args.project,
            include_inactive=args.include_inactive,
        )
        index.close()
        if out_path is None:
            print(res["payload"], end="")
        else:
            print(json.dumps({"count": res["count"], "format": res["format"], "output": res["output"]}, indent=2))
        return 0

    if args.command == "import":
        src = Path(args.path).expanduser().resolve()
        if not src.exists():
            print(f"ERROR: Source path not found: {src}", file=sys.stderr)
            return 2
        index = _make_index(settings, with_embedder=True)
        index.sync_vault()
        res = import_memories(index, src, fmt=args.format, default_project=args.project)
        index.close()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "reindex":
        index = _make_index(settings, with_embedder=True)
        info = index.sync_vault()
        info["wal_checkpoint"] = index.checkpoint()
        index.close()
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "search":
        index = _make_index(settings, with_embedder=True, with_llm=args.deep)
        index.sync_vault()
        hits = index.recall(
            query=args.query,
            project=args.project,
            since=args.since,
            until=args.until,
            as_of=args.as_of,
            deep=args.deep,
            limit=args.limit,
        )
        index.close()
        print(
            json.dumps(
                [
                    {
                        "id": h.id,
                        "title": h.title,
                        "type": h.memory_type,
                        "project": h.project,
                        "score": h.score,
                        "summary": h.summary,
                        "related_ids": h.related_ids,
                    }
                    for h in hits
                ],
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if args.command == "ui":
        host = args.host
        if host not in ("127.0.0.1", "localhost", "::1"):
            print(
                "ERROR: `brain ui` only binds to loopback addresses (127.0.0.1, localhost, ::1).",
                file=sys.stderr,
            )
            return 2
        index = _make_index(settings, with_embedder=False)
        index.sync_vault()
        ui_app = create_ui_app(index)
        url = f"http://{host}:{args.port}"
        print(f"Second Brain Explorer running at {url}")
        if not args.no_browser:
            threading.Timer(0.5, lambda: webbrowser.open(url)).start()
        uvicorn.run(ui_app, host=host, port=args.port, log_level="warning")
        return 0

    if args.command == "serve":
        host = args.host or settings.host
        port = args.port or settings.port
        if args.host or args.port:
            settings = Settings(
                vault_dir=settings.vault_dir,
                db_path=settings.db_path,
                skills_dir=settings.skills_dir,
                host=host,
                port=port,
                auth_token=settings.auth_token,
                embedding_provider=settings.embedding_provider,
                embedding_model=settings.embedding_model,
                embedding_dims=settings.embedding_dims,
                llm_provider=settings.llm_provider,
                llm_model_fast=settings.llm_model_fast,
                llm_model_smart=settings.llm_model_smart,
                gemini_api_key=settings.gemini_api_key,
                ollama_base_url=settings.ollama_base_url,
                raw_dir=settings.raw_dir,
                push_notify_url=settings.push_notify_url,
                push_notify_token=settings.push_notify_token,
                trust_tailscale_header=settings.trust_tailscale_header,
                min_score=settings.min_score,
                backup_repo=settings.backup_repo,
            )

        if (
            not args.stdio
            and not settings.auth_token
            and host not in ("127.0.0.1", "localhost", "::1")
            and not args.allow_insecure_no_auth
        ):
            print(
                "ERROR: BRAIN_AUTH_TOKEN is required when binding HTTP to a non-loopback host. "
                "Generate one with `brain token` or pass --allow-insecure-no-auth.",
                file=sys.stderr,
            )
            return 2

        app, mcp, _ = create_asgi_app(settings)
        if args.stdio:
            mcp.run(transport="stdio")
        else:
            uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
