"""CLI entrypoint for Second Brain MCP (`brain serve|reindex|search|doctor|token`)."""

from __future__ import annotations

import argparse
import json
import secrets
import sys
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .backup import init_vault_backup, run_vault_backup, sync_vault_git
from .config import Settings
from .connector import connect_ides
from .index import MemoryIndex
from .selftest import run_stdio_smoke_test
from .server import create_asgi_app
from .skills_loader import load_skills
from .transfer import export_memories, import_memories
from .vault import MarkdownVault
from .web_ui import create_ui_app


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

    sub.add_parser("reindex", help="Rebuild/sync SQLite FTS5 index from Markdown vault")

    search_p = sub.add_parser("search", help="Test local recall query from CLI")
    search_p.add_argument("query", help="Search query")
    search_p.add_argument("--project", default=None, help="Optional project scope")
    search_p.add_argument("--limit", type=int, default=5, help="Max results")

    doc_p = sub.add_parser("doctor", help="Check vault, SQLite FTS5, skills, and auth status")
    doc_p.add_argument(
        "--smoke",
        action="store_true",
        help="Run an isolated end-to-end stdio MCP round-trip test",
    )
    sub.add_parser("token", help="Generate a secure random Bearer token")

    conn_p = sub.add_parser(
        "connect",
        help="Connect Antigravity, VS Code, and OpenCode (MCP + always-on global rules)",
    )
    conn_p.add_argument("--mode", choices=["stdio", "http"], default="stdio", help="Transport mode")
    conn_p.add_argument("--url", default="", help="Remote MCP URL (required for --mode http)")
    conn_p.add_argument("--token", default="", help="Bearer token (required for --mode http)")
    conn_p.add_argument(
        "--ides",
        default="auto",
        help="Comma-separated IDEs: auto, all, antigravity, vscode, opencode, claude, cursor (default: auto)",
    )
    conn_p.add_argument("--dry-run", action="store_true", help="Preview changes without writing files")
    conn_p.add_argument("--no-rules", action="store_true", help="Skip always-on global rules")
    conn_p.add_argument("--no-skills", action="store_true", help="Skip local SKILL.md wrappers")
    conn_p.add_argument(
        "--vault-dir",
        default="",
        help="Use a custom shared vault directory (OneDrive, Google Drive, iCloud, Syncthing); brain.db stays local",
    )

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

    exp_p = sub.add_parser("export", help="Export non-private memories to JSONL or JSON")
    exp_p.add_argument("--format", choices=["jsonl", "json"], default="jsonl", help="Export format")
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
            dry_run=args.dry_run,
        )
        for act in actions:
            print(f"- {act}")
        print("\nNext steps:")
        print("1. Open a NEW session in Antigravity / OpenCode (or Reload Window in VS Code).")
        print("2. In VS Code Chat, switch to Agent mode so MCP tools are active.")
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
            vault = MarkdownVault(settings.vault_dir)
            index = MemoryIndex(vault=vault, db_path=settings.db_path, min_score=settings.min_score)
            res["reindex"] = index.sync_vault()
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("status") in ("ok", "clean") else 1

    if args.command == "prune":
        vault = MarkdownVault(settings.vault_dir)
        index = MemoryIndex(vault=vault, db_path=settings.db_path, min_score=settings.min_score)
        index.sync_vault()
        res = index.prune_inactive(older_than_days=args.older_than, dry_run=not args.apply)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "doctor":
        vault = MarkdownVault(settings.vault_dir)
        index = MemoryIndex(vault=vault, db_path=settings.db_path, min_score=settings.min_score)
        sync_info = index.sync_vault()
        skills = load_skills(settings.skills_dir)
        report = {
            "status": "ok",
            "vault_dir": str(settings.vault_dir),
            "db_path": str(settings.db_path),
            "skills_dir": str(settings.skills_dir),
            "auth_token_configured": bool(settings.auth_token),
            "embedding_provider": settings.embedding_provider,
            "backup_repo_configured": bool(settings.backup_repo),
            "memories": sync_info,
            "hygiene": index.hygiene_report(),
            "skills": [s.name for s in skills],
        }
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
        vault = MarkdownVault(settings.vault_dir)
        index = MemoryIndex(vault=vault, db_path=settings.db_path, min_score=settings.min_score)
        index.sync_vault()
        out_path = Path(args.output).expanduser().resolve() if args.output else None
        res = export_memories(
            index,
            output_path=out_path,
            fmt=args.format,
            include_inactive=args.include_inactive,
        )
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
        vault = MarkdownVault(settings.vault_dir)
        index = MemoryIndex(vault=vault, db_path=settings.db_path, min_score=settings.min_score)
        index.sync_vault()
        res = import_memories(index, src, fmt=args.format, default_project=args.project)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "reindex":
        vault = MarkdownVault(settings.vault_dir)
        index = MemoryIndex(vault=vault, db_path=settings.db_path, min_score=settings.min_score)
        info = index.sync_vault()
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "search":
        vault = MarkdownVault(settings.vault_dir)
        index = MemoryIndex(vault=vault, db_path=settings.db_path, min_score=settings.min_score)
        index.sync_vault()
        hits = index.recall(query=args.query, project=args.project, limit=args.limit)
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
        vault = MarkdownVault(settings.vault_dir)
        index = MemoryIndex(vault=vault, db_path=settings.db_path, min_score=settings.min_score)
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
                min_score=settings.min_score,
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
            uvicorn.run(app, host=host, port=port, log_level="info")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
