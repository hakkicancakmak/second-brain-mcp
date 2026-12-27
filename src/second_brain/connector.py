"""Cross-platform IDE connector for Antigravity, VS Code, and OpenCode."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, Iterable

from .config import Settings

MARKER_START = "<!-- second-brain:start -->"
MARKER_END = "<!-- second-brain:end -->"

ALWAYS_ON_RULE = """\
# Second Brain (Always-On Memory Rule)

You are connected to the user's persistent `second-brain` MCP server. **Even when the user does NOT mention `second-brain` or MCP by name:**

1. **Before answering questions about preferences, style, past decisions, bugfixes, or project history** (e.g. *"how do I prefer X?"*, *"what did we decide?"*, or the equivalent in the user's language), **IMMEDIATELY call `recall(query="...")`** (or `list_memories(...)` / `get_project_context(project="...")`). Never guess from general knowledge first.
2. If the first `recall` returns 0 hits, retry once with broader keywords or synonyms (including English + the user's language, e.g. `preference`, `style`, `decision`). Call `read_memory(memory_id="...")` on relevant hits.
3. **When starting a project task**, call `get_project_context(project="<repo-or-project-name>")`.
4. **When saving lasting preferences, architectural decisions, patterns, or non-obvious bugfixes**, keep notes short and atomic (10–30 lines; no raw logs or full files) with 5–8 multilingual `keywords` (English + the user's language if non-English). Use `update_memory` to refine existing notes and `supersede_memory` when replacing an older decision. Never store secrets, passwords, API keys, or tokens.\
"""

LOCAL_SKILL_WRAPPER = """\
---
name: second-brain
description: >-
  Connects to the user's central Second Brain MCP server for persistent project
  context, architectural decisions, bugfixes, and preferences across all IDEs.
  Always invoke this when the user asks about their preferences, past decisions,
  notes, or mentions @second-brain.
---

# Central Second Brain (Mandatory MCP Tool Usage)

You are connected to the `second-brain` MCP server. **NEVER** guess or give generic advice when this skill is triggered — **ALWAYS call the `second-brain` MCP tools BEFORE answering**:

1. **Recalling preferences, decisions, or notes:**
   - When the user asks anything like *"how do I prefer X?"*, *"what did we decide?"*, or the equivalent in the user's language, or invokes `@second-brain <question>`, **immediately call `recall(query="<keywords>")`** (e.g. `recall(query="code style")`).
   - If the first query returns 0 results, retry with broader or multilingual synonyms (e.g. `preference`, `style`, `decision`).
   - Call `read_memory(memory_id="...")` on relevant hits and answer directly from the retrieved memory.
2. **Starting work in a project:**
   - Call `get_project_context(project="<project-name>")` or `recall(query="...", project="<project-name>")`.
3. **Saving new memories:**
   - When asked to save/remember a decision, bugfix, pattern, or preference, immediately call `remember(...)` with 5-8 multilingual `keywords` (English + the user's language if non-English).
4. **Updating & Privacy:**
   - Use `supersede_memory(old_id, ...)` when replacing an older decision.
   - Never store secrets, passwords, API keys, or tokens.
"""


def resolve_brain_command() -> list[str]:
    """Return the best command vector to launch `brain serve --stdio`."""
    exe_dir = Path(sys.executable).resolve().parent
    for candidate_name in ("brain.exe", "brain"):
        candidate = exe_dir / candidate_name
        if candidate.exists():
            return [str(candidate), "serve", "--stdio"]
    return [sys.executable, "-m", "second_brain.cli", "serve", "--stdio"]


def _backup_if_exists(path: Path) -> None:
    if path.exists():
        shutil.copy2(path, Path(f"{path}.bak"))


def upsert_json_server(
    path: Path,
    root_key: str,
    server_key: str,
    entry: dict[str, Any],
    *,
    dry_run: bool = False,
) -> str:
    """Safely insert or update an MCP server entry in a JSON config file."""
    if dry_run:
        return f"[dry-run] would update JSON: {path} ({root_key}.{server_key})"

    data: dict[str, Any] = {}
    if path.exists():
        raw = path.read_text(encoding="utf-8-sig").strip()
        if raw:
            parsed = json.loads(raw)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object in {path}")
            data = parsed
        _backup_if_exists(path)

    root_obj = data.get(root_key)
    if not isinstance(root_obj, dict):
        root_obj = {}
        data[root_key] = root_obj
    root_obj[server_key] = entry

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return f"updated JSON: {path} ({root_key}.{server_key})"


def upsert_marked_block(
    path: Path,
    block_body: str,
    *,
    dry_run: bool = False,
) -> str:
    """Idempotently insert or update a marked rule block without clobbering user text."""
    marked = f"{MARKER_START}\n{block_body.strip()}\n{MARKER_END}"
    if dry_run:
        return f"[dry-run] would update rule: {path}"

    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(marked + "\n", encoding="utf-8")
        return f"created rule: {path}"

    existing = path.read_text(encoding="utf-8")
    _backup_if_exists(path)

    if MARKER_START in existing and MARKER_END in existing:
        before, rest = existing.split(MARKER_START, 1)
        _, after = rest.split(MARKER_END, 1)
        updated = (before.rstrip() + "\n\n" + marked + "\n" + after.lstrip()).strip() + "\n"
        path.write_text(updated, encoding="utf-8")
        return f"updated rule block: {path}"

    if existing.lstrip().startswith("# Second Brain (Always-On Memory Rule)"):
        path.write_text(marked + "\n", encoding="utf-8")
        return f"migrated rule block: {path}"

    separator = "\n\n" if existing.strip() else ""
    path.write_text(existing.rstrip() + separator + marked + "\n", encoding="utf-8")
    return f"appended rule block: {path}"


def _write_text_file(path: Path, content: str, *, dry_run: bool = False) -> str:
    if dry_run:
        return f"[dry-run] would write file: {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _backup_if_exists(path)
    path.write_text(content, encoding="utf-8")
    return f"wrote file: {path}"


def detect_installed_ides(
    home_dir: Path,
    appdata_dir: Path | None = None,
    plat: str | None = None,
) -> list[str]:
    """Detect which supported IDEs appear to be installed on this machine."""
    detected: list[str] = []
    p = (plat or sys.platform).lower()

    if (home_dir / ".gemini").exists():
        detected.append("antigravity")

    vs_code_dir = (
        (appdata_dir or (home_dir / "AppData" / "Roaming")) / "Code"
        if p.startswith("win")
        else (
            home_dir / "Library" / "Application Support" / "Code"
            if p == "darwin"
            else home_dir / ".config" / "Code"
        )
    )
    if (home_dir / ".copilot").exists() or (home_dir / ".vscode").exists() or vs_code_dir.exists():
        detected.append("vscode")

    if (home_dir / ".config" / "opencode").exists():
        detected.append("opencode")

    if (home_dir / ".claude").exists() or (home_dir / ".claude.json").exists():
        detected.append("claude")

    if (home_dir / ".cursor").exists():
        detected.append("cursor")

    return detected


def _quote_cmd_arg(val: str) -> str:
    """Quote a CLI argument only when it contains whitespace (Windows cmd /c safe)."""
    if any(ch.isspace() for ch in val):
        return f'"{val}"'
    return val


def _build_hook_command(brain_bin: str, event: str, settings: Settings, *, fmt: str = "text") -> str:
    parts = [
        _quote_cmd_arg(brain_bin),
        "hook",
        event,
    ]
    if fmt != "text":
        parts.extend(["--format", fmt])
    parts.extend(
        [
            "--vault-dir",
            _quote_cmd_arg(str(settings.vault_dir)),
            "--db-path",
            _quote_cmd_arg(str(settings.db_path)),
        ]
    )
    return " ".join(parts)


def _upsert_antigravity_hooks(
    path: Path,
    brain_bin: str,
    settings: Settings,
    *,
    dry_run: bool = False,
) -> str:
    """Idempotently install Antigravity native SessionStart lifecycle hook in `~/.gemini/config/hooks.json`."""
    if dry_run:
        return f"[dry-run] would install Antigravity hooks: {path}"
    data: dict[str, Any] = {}
    if path.exists():
        raw = path.read_text(encoding="utf-8-sig").strip()
        if raw:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
        _backup_if_exists(path)

    data["second-brain"] = {
        "enabled": True,
        "SessionStart": [
            {
                "type": "command",
                "command": _build_hook_command(brain_bin, "session-start", settings, fmt="antigravity"),
                "timeout": 10,
            }
        ],
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return f"installed Antigravity lifecycle hooks: {path} (SessionStart)"


def _upsert_claude_hooks(
    path: Path,
    brain_bin: str,
    settings: Settings,
    *,
    dry_run: bool = False,
) -> str:
    """Idempotently install Claude Code lifecycle hooks (SessionStart, PreCompact, Stop)."""
    if dry_run:
        return f"[dry-run] would install lifecycle hooks: {path}"
    data: dict[str, Any] = {}
    if path.exists():
        raw = path.read_text(encoding="utf-8-sig").strip()
        if raw:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                data = parsed
        _backup_if_exists(path)

    hooks_root = data.get("hooks")
    if not isinstance(hooks_root, dict):
        hooks_root = {}
        data["hooks"] = hooks_root

    hook_specs = {
        "SessionStart": _build_hook_command(brain_bin, "session-start", settings),
        "PreCompact": _build_hook_command(brain_bin, "pre-compact", settings),
        "Stop": _build_hook_command(brain_bin, "stop", settings),
    }
    for event_name, cmd_str in hook_specs.items():
        entries = hooks_root.get(event_name)
        if not isinstance(entries, list):
            entries = []
        # Remove previous second-brain hook entries for idempotency
        cleaned = [
            e
            for e in entries
            if not (
                isinstance(e, dict)
                and any(
                    isinstance(h, dict) and " hook " in str(h.get("command", "")) and "brain" in str(h.get("command", "")).lower()
                    for h in (e.get("hooks") or [])
                )
            )
        ]
        cleaned.append(
            {
                "matcher": "*",
                "hooks": [{"type": "command", "command": cmd_str}],
            }
        )
        hooks_root[event_name] = cleaned

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return f"installed lifecycle hooks: {path} (SessionStart, PreCompact, Stop)"


def connect_ides(
    settings: Settings,
    *,
    mode: str = "stdio",
    url: str = "",
    token: str = "",
    ides: Iterable[str] = ("antigravity", "vscode", "opencode"),
    install_rules: bool = True,
    install_skills: bool = True,
    install_hooks: bool = False,
    dry_run: bool = False,
    home: Path | None = None,
    appdata: Path | None = None,
    platform: str | None = None,
) -> list[str]:
    """Configure MCP entries, always-on global rules, and skill wrappers for selected IDEs."""
    if mode not in ("stdio", "http"):
        raise ValueError("mode must be 'stdio' or 'http'")
    if mode == "http" and (not url or not token):
        raise ValueError("url and token are required when mode='http'")

    home_dir = home or Path.home()
    plat = (platform or sys.platform).lower()
    appdata_raw = os.getenv("APPDATA")
    appdata_dir = appdata or (Path(appdata_raw) if appdata_raw else None)

    raw_selected = {i.strip().lower() for i in ides if i.strip()}
    if "all" in raw_selected:
        selected = {"antigravity", "vscode", "opencode", "claude", "cursor", "windsurf", "zed"}
    elif "auto" in raw_selected or not raw_selected:
        detected = detect_installed_ides(home_dir, appdata_dir, plat)
        selected = set(detected) if detected else {"antigravity", "vscode", "opencode"}
    else:
        selected = raw_selected

    actions: list[str] = []

    cmd = resolve_brain_command()
    env_map = {
        "BRAIN_VAULT_DIR": str(settings.vault_dir),
        "BRAIN_DB_PATH": str(settings.db_path),
        "BRAIN_SKILLS_DIR": str(settings.skills_dir),
    }
    if settings.embedding_provider and settings.embedding_provider != "none":
        env_map["BRAIN_EMBEDDING_PROVIDER"] = settings.embedding_provider
    if settings.embedding_model:
        env_map["BRAIN_EMBEDDING_MODEL"] = settings.embedding_model
    if settings.llm_provider and settings.llm_provider != "none":
        env_map["BRAIN_LLM_PROVIDER"] = settings.llm_provider

    if "antigravity" in selected:
        ag_mcp = home_dir / ".gemini" / "config" / "mcp_config.json"
        if mode == "stdio":
            ag_entry: dict[str, Any] = {
                "command": cmd[0],
                "args": cmd[1:],
                "env": env_map,
                "tools": {
                    "get_project_context": {"eager": True},
                    "recall": {"eager": True},
                    "read_memory": {"eager": True},
                    "remember": {"eager": True},
                },
            }
        else:
            ag_entry = {
                "serverUrl": url,
                "headers": {"Authorization": f"Bearer {token}"},
                "tools": {
                    "get_project_context": {"eager": True},
                    "recall": {"eager": True},
                    "read_memory": {"eager": True},
                    "remember": {"eager": True},
                },
            }
        actions.append(upsert_json_server(ag_mcp, "mcpServers", "second-brain", ag_entry, dry_run=dry_run))
        if install_rules:
            actions.append(
                upsert_marked_block(home_dir / ".gemini" / "config" / "GEMINI.md", ALWAYS_ON_RULE, dry_run=dry_run)
            )
        if install_skills:
            actions.append(
                _write_text_file(
                    home_dir / ".gemini" / "config" / "skills" / "second-brain" / "SKILL.md",
                    LOCAL_SKILL_WRAPPER,
                    dry_run=dry_run,
                )
            )
        if install_hooks:
            actions.append(
                _upsert_antigravity_hooks(
                    home_dir / ".gemini" / "config" / "hooks.json",
                    cmd[0],
                    settings,
                    dry_run=dry_run,
                )
            )

    if "vscode" in selected:
        copilot_dir = home_dir / ".copilot"
        vs_mcp = copilot_dir / "mcp-config.json"
        if mode == "stdio":
            vs_entry: dict[str, Any] = {
                "type": "stdio",
                "command": cmd[0],
                "args": cmd[1:],
                "tools": ["*"],
                "env": env_map,
            }
        else:
            vs_entry = {
                "type": "http",
                "url": url,
                "tools": ["*"],
                "headers": {"Authorization": f"Bearer {token}"},
            }
        actions.append(upsert_json_server(vs_mcp, "mcpServers", "second-brain", vs_entry, dry_run=dry_run))
        if install_rules:
            actions.append(
                upsert_marked_block(copilot_dir / "copilot-instructions.md", ALWAYS_ON_RULE, dry_run=dry_run)
            )

    if "opencode" in selected:
        oc_mcp = home_dir / ".config" / "opencode" / "opencode.json"
        if mode == "stdio":
            oc_entry: dict[str, Any] = {
                "type": "local",
                "command": cmd,
                "environment": env_map,
                "enabled": True,
            }
        else:
            oc_entry = {
                "type": "remote",
                "url": url,
                "enabled": True,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        actions.append(upsert_json_server(oc_mcp, "mcp", "second-brain", oc_entry, dry_run=dry_run))
        if install_rules:
            actions.append(
                upsert_marked_block(home_dir / ".config" / "opencode" / "AGENTS.md", ALWAYS_ON_RULE, dry_run=dry_run)
            )
        if install_skills:
            actions.append(
                _write_text_file(
                    home_dir / ".agents" / "skills" / "second-brain" / "SKILL.md",
                    LOCAL_SKILL_WRAPPER,
                    dry_run=dry_run,
                )
            )

    if "claude" in selected:
        claude_mcp = home_dir / ".claude.json"
        if mode == "stdio":
            claude_entry: dict[str, Any] = {
                "type": "stdio",
                "command": cmd[0],
                "args": cmd[1:],
                "env": env_map,
            }
        else:
            claude_entry = {
                "type": "http",
                "url": url,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        actions.append(upsert_json_server(claude_mcp, "mcpServers", "second-brain", claude_entry, dry_run=dry_run))
        if install_rules:
            actions.append(
                upsert_marked_block(home_dir / ".claude" / "CLAUDE.md", ALWAYS_ON_RULE, dry_run=dry_run)
            )
        if install_hooks:
            actions.append(
                _upsert_claude_hooks(home_dir / ".claude" / "settings.json", cmd[0], settings, dry_run=dry_run)
            )

    if "cursor" in selected:
        cursor_mcp = home_dir / ".cursor" / "mcp.json"
        if mode == "stdio":
            cursor_entry: dict[str, Any] = {
                "command": cmd[0],
                "args": cmd[1:],
                "env": env_map,
            }
        else:
            cursor_entry = {
                "url": url,
                "headers": {"Authorization": f"Bearer {token}"},
            }
        actions.append(upsert_json_server(cursor_mcp, "mcpServers", "second-brain", cursor_entry, dry_run=dry_run))
        if install_rules:
            cursor_rule = (
                "---\n"
                "description: Second Brain MCP always-on memory rule\n"
                "alwaysApply: true\n"
                "---\n\n"
                f"{ALWAYS_ON_RULE}\n"
            )
            actions.append(
                _write_text_file(
                    home_dir / ".cursor" / "rules" / "second-brain.mdc",
                    cursor_rule,
                    dry_run=dry_run,
                )
            )
        if install_hooks:
            cursor_hooks = {
                "version": 1,
                "hooks": {
                    "sessionStart": [{"command": _build_hook_command(cmd[0], "session-start", settings)}],
                    "stop": [{"command": _build_hook_command(cmd[0], "stop", settings)}],
                },
            }
            actions.append(
                _write_text_file(
                    home_dir / ".cursor" / "hooks.json",
                    json.dumps(cursor_hooks, indent=2, ensure_ascii=False) + "\n",
                    dry_run=dry_run,
                )
            )

    if "windsurf" in selected:
        ws_mcp = home_dir / ".codeium" / "windsurf" / "mcp_config.json"
        ws_entry: dict[str, Any] = (
            {"command": cmd[0], "args": cmd[1:], "env": env_map}
            if mode == "stdio"
            else {"serverUrl": url, "headers": {"Authorization": f"Bearer {token}"}}
        )
        actions.append(upsert_json_server(ws_mcp, "mcpServers", "second-brain", ws_entry, dry_run=dry_run))

    if "zed" in selected:
        zed_cfg = home_dir / ".config" / "zed" / "settings.json"
        zed_entry: dict[str, Any] = (
            {"command": {"path": cmd[0], "args": cmd[1:], "env": env_map}}
            if mode == "stdio"
            else {"url": url, "headers": {"Authorization": f"Bearer {token}"}}
        )
        actions.append(upsert_json_server(zed_cfg, "context_servers", "second-brain", zed_entry, dry_run=dry_run))

    return actions
