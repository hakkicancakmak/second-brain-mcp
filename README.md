# Second Brain MCP

[![CI](https://github.com/cancakmk/second-brain-mcp/actions/workflows/ci.yml/badge.svg)](https://github.com/cancakmk/second-brain-mcp/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/second-brain-mcp-server.svg)](https://pypi.org/project/second-brain-mcp-server/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![MCP + SEP-2640](https://img.shields.io/badge/MCP-SEP--2640-purple.svg)](https://modelcontextprotocol.io)
[![Multilingual Search](https://img.shields.io/badge/search-Multilingual%20Unicode%20%2B%20CJK-orange.svg)](#why-second-brain-mcp)

A **cross-IDE, Markdown-first, zero-API-key** persistent memory server for AI coding agents — built on the **Model Context Protocol (MCP)** and **SQLite FTS5**, with **multilingual Unicode + CJK search optimization**.

Works out of the box with **Google Antigravity**, **VS Code (1.149+ Copilot Harness)**, **OpenCode**, and any MCP-compatible client on **Windows, macOS, and Linux**.

> [!NOTE]
> **Current Scope & Language Support:** At this stage, Second Brain MCP is designed primarily for **local personal computer use (`stdio` mode)** with zero open network ports. Its retrieval engine supports **multilingual search out of the box** — Unicode NFKD folding for European & Turkish scripts (`İ/ı`, `ß`, `é`, `ñ`, `ø`, `ł`), full support for Cyrillic, Arabic, Greek, Hebrew, and Korean, plus built-in zero-dependency **CJK (Chinese/Japanese) segmentation** — all in ~1 ms with zero embeddings. Remote HTTP mode is optional and intended only for private VPNs or TLS-protected proxies (see [Security](#security)).

---

## Architecture

### 1. SEP-2640 Native IDEs

![Second Brain MCP — SEP-2640 Native IDEs](docs/assets/architecture-sep2640.jpg)

### 2. Standard MCP IDEs

![Second Brain MCP — Standard MCP IDEs](docs/assets/architecture-standard.jpg)

> [!TIP]
> **Future-Proof (Zero-Config Upgrade when an IDE adds SEP-2640):** Second Brain MCP already exposes the `io.modelcontextprotocol/skills` extension (`skills/list` & `skills/get`) with live reload. As soon as any Standard MCP IDE ships SEP-2640 support, **no code changes or reinstall are needed**:
> - **Automatic discovery:** The IDE negotiates `io.modelcontextprotocol/skills` on connect and immediately sees every skill under `skills/` (`memory-workflow`, `session-distill`, and any custom skills you add).
> - **Centralized live reload:** Edit or add a `SKILL.md` once under `skills/` and every SEP-2640 IDE picks it up without restarting the server or copying files into per-IDE folders.
> - **Progressive disclosure:** IDEs fetch lightweight skill metadata via `skills/list` and load the full `SKILL.md` via `skills/get` only when relevant, keeping token usage low.
> - **No conflict with always-on rules:** Your `GEMINI.md` / `AGENTS.md` / `copilot-instructions.md` always-on block continues to guarantee reflexive `recall` calls; you can optionally run `brain connect --no-skills` to skip local `SKILL.md` copies.

---

## Cross-IDE Demo

1. **In Antigravity:** *"Save my preference: always keep code explanations concise with TypeScript examples."*  
   → Calls `remember(memory_type="preference", keywords=["code style", "concise", "typescript", "explanation", ...])` and writes `vault/preferences/pref-....md`.
2. **Later, in VS Code or OpenCode (without mentioning MCP):** *"How do I like code explanations?"* (or the equivalent in any language matching your saved keywords)  
   → Automatically calls `recall(...)` → `read_memory(...)` (~1 ms) and answers from your saved preference.
3. **When a decision changes:** *"We switched from SQLite queue to Redis Streams."*  
   → Calls `supersede_memory(old_id, ...)` so future sessions recall Redis Streams while preserving the decision history.

---

## Install with Your AI Agent (1 Prompt)

Paste this prompt into Antigravity, VS Code (Agent mode), or OpenCode:

```text
Read https://github.com/cancakmk/second-brain-mcp and install Second Brain MCP on my machine.
Install `second-brain-mcp-server` globally from PyPI (`uv tool install second-brain-mcp-server` or `pip install second-brain-mcp-server`) — or clone into ~/second-brain-mcp if I need custom skills —
then run `brain doctor --smoke` and `brain connect`, and verify it works.
```

### Agent Installation Protocol

If you are an AI coding agent setting this up for a user, follow these steps exactly:

1. **Install `second-brain-mcp-server` permanently** (NEVER inside the user's active project repository):
   - **Recommended (`uv`):**
     ```bash
     uv tool install second-brain-mcp-server
     ```
   - **Fallback (`pip`, Python 3.11+ required):**
     ```bash
     pip install second-brain-mcp-server
     ```
   - **Source install (if the user wants to customize `skills/` or self-host):**
     ```bash
     git clone https://github.com/cancakmk/second-brain-mcp.git ~/second-brain-mcp
     cd ~/second-brain-mcp
     uv sync
     ```
2. **Verify the engine, FTS5, and end-to-end stdio MCP round-trip:**
   ```bash
   brain doctor --smoke   # or `uv run brain doctor --smoke` for source installs
   ```
3. **Auto-connect installed IDEs (MCP + always-on global rules):**
   ```bash
   brain connect          # auto-detects installed IDEs (--ides all to configure all 3)
   ```
4. **Finish & remind the user:**
   - Tell the user to open a **new session** in Antigravity / OpenCode, or reload VS Code and use **Agent** mode.

---

## Why Second Brain MCP?

- **One Memory Across All IDEs:** Switch between Antigravity, VS Code, and OpenCode without losing architectural decisions, bugfixes, patterns, or personal preferences.
- **Markdown as Truth (Obsidian-Compatible):** Every memory is a plain `.md` file with YAML frontmatter under `vault/`. You own your data forever; `data/brain.db` is a derived index that rebuilds anytime via `brain reindex`.
- **Fast, Local, Zero-Embedding Search:** Weighted SQLite FTS5 BM25 (`title > tags & keywords > summary > body`), multilingual Unicode + CJK normalization (`İ/ı`, `ß`, `é`, `ø`, Cyrillic, Arabic, Korean, Chinese/Japanese), multilingual keyword matching, `[[wikilink]]` 1-hop graph expansion, project scoping, `supersedes` chains, and abstention filtering (~1 ms on 500 notes).
- **Automatic IDE Behavior:** `brain connect` installs both the MCP server entry and **always-on global rules** so agents automatically recall and remember without needing `@second-brain` in every prompt.
- **Optional Self-Hosting (Raspberry Pi / Docker):** Run locally via `stdio` with zero background daemons, or deploy remotely via Streamable HTTP + Bearer auth + Tailscale.

---

## Manual Quickstart

**Requirements:** Python 3.11+ (or [`uv`](https://docs.astral.sh/uv/), which installs Python automatically).

```bash
# Option A — Install from PyPI (no git clone needed)
uv tool install second-brain-mcp-server
# (or: pip install second-brain-mcp-server)
brain doctor --smoke
brain connect

# Option B — Clone from GitHub (recommended for editing skills/ or self-hosting)
git clone https://github.com/cancakmk/second-brain-mcp.git ~/second-brain-mcp
cd ~/second-brain-mcp
uv sync
uv run brain doctor
uv run brain connect --dry-run   # preview changes
uv run brain connect             # configure detected IDEs
```

> Existing IDE configs and rule files are backed up (`.bak`), and user rules in `GEMINI.md` / `AGENTS.md` / `copilot-instructions.md` are preserved using `<!-- second-brain:start -->` markers.

---

## Supported IDEs & Protocol Compatibility

The server speaks standard **MCP (JSON-RPC 2.0)** over **`stdio`** and **`Streamable HTTP` (`/mcp`)**, and also implements **SEP-2640 (`io.modelcontextprotocol/skills` — Skills over MCP)** alongside standard MCP `Resources` and `Prompts`.

| IDE / Client | Transport | SEP-2640 (`skills/list`) | Config File | Always-On Rule File |
| :--- | :--- | :---: | :--- | :--- |
| **VS Code (1.147+ / 1.149+)** | `stdio` / HTTP | **Native** | `~/.copilot/mcp-config.json` | `~/.copilot/copilot-instructions.md` |
| **Claude / Claude Code** | `stdio` / HTTP | **Native** | `~/.claude.json` (`brain connect`) | `~/.claude/CLAUDE.md` |
| **Google Antigravity** | `stdio` / HTTP | Via `Resources` + `brain connect` | `~/.gemini/config/mcp_config.json` | `~/.gemini/config/GEMINI.md` |
| **OpenCode** | `local` / remote | Via `Resources` + `brain connect` | `~/.config/opencode/opencode.json` | `~/.config/opencode/AGENTS.md` |
| **Cursor** | `stdio` / HTTP | Via `Resources` + `brain connect` | `~/.cursor/mcp.json` | `~/.cursor/rules/second-brain.mdc` |
| **Windsurf, JetBrains, Zed, Cline, Roo Code** | `brain serve --stdio` or `/mcp` | Via `Resources` + `Prompts` | See [clients/](clients/) | — |

> **Why both?** Clients with native **SEP-2640** support automatically discover server-hosted skills (`skills/list`, `skills/get`, `resources/read`), while all other MCP clients get the exact same workflows via `brain connect`'s always-on rules and standard MCP `Resources`.

---

## MCP Tools

| Tool | Purpose |
| :--- | :--- |
| `get_project_context` | Load active decisions, patterns, project summary, and global preferences for a project |
| `recall` | Search memories with weighted BM25, multilingual Unicode + CJK normalization, optional `[semantic]` RRF hybrid fusion, `source_refs`, and 1-hop links |
| `list_memories` | Browse recent active memories filtered by project or type |
| `read_memory` | Read the full Markdown content and metadata (including typed `relations` and `source_refs`) |
| `remember` | Save a new `decision`, `bugfix`, `pattern`, `preference`, `project`, or `note` with optional typed `relations` & `source_refs` |
| `update_memory` | Update an existing memory in-place (or append notes/keywords/relations/source_refs) |
| `supersede_memory` | Replace an outdated decision with a new one while linking history |
| `forget_memory` | Safely archive a memory (`status: archived`) without deleting the file |
| `restore_memory` | Restore an `archived` or `superseded` memory back to `active` |
| `brain_health` | Audit vault counts, missing summaries, untagged notes, broken links, orphan IDs, and potential duplicates |
| `open_brain_ui` | Open the interactive **Second Brain Explorer** graph & note UI (MCP App `ui://`) |

---

## Interactive Graph UI (MCP App + `brain ui`)

![Second Brain Explorer UI Demo](docs/assets/explorer-demo.gif)

Explore your memories, `[[wikilink]]` connections, and `supersedes` chains visually without leaving your workflow:

- **Inside MCP App-capable IDEs (e.g., Antigravity):** Open **Second Brain** from the side-pane **`+`** menu, the left sidebar, or ask your agent to call `open_brain_ui`. Includes one-click **Attach to Chat** (`updateModelContext`) and automatic dark/light theme matching.
- **In any browser (all IDEs):** Run:
  ```bash
  brain ui   # opens http://127.0.0.1:8765 (loopback-only)
  ```
- **Zero Node.js required:** Ships as a self-contained single-file HTML bundle inside the Python package. Private notes (`visibility: private`) are strictly excluded.

---

## CLI Commands (`brain`)

Run any command with `uv run brain <command>` (or `.venv/bin/brain` / `.venv\Scripts\brain.exe`):

| Command | Flags / Options | Description |
| :--- | :--- | :--- |
| `brain serve` | `--stdio`, `--host`, `--port` | Start the MCP server (`stdio` for local IDEs, or Streamable HTTP `/mcp` for remote) |
| `brain connect` | `--mode {stdio,http}`, `--url`, `--token`, `--ides {auto,all,...}`, `--vault-dir PATH`, `--dry-run`, `--no-rules`, `--no-skills` | Connect detected IDEs with MCP entries and always-on rules |
| `brain doctor` | `--smoke` | Check vault, SQLite FTS5, hygiene, skills, and optionally run an isolated end-to-end stdio MCP test |
| `brain reindex` | — | Rebuild/sync the SQLite FTS5 index from `vault/` Markdown files |
| `brain search <query>` | `--project`, `--limit` | Test a `recall` query directly from the terminal |
| `brain backup` | `--init [REMOTE_URL]`, `--no-push` | Commit and push `vault/` Markdown notes to any private Git repo |
| `brain sync` | `--no-pull`, `--no-push` | Two-way Git sync (`commit` → `pull --rebase` → `push` → `reindex`) across multiple devices |
| `brain prune` | `--older-than N`, `--apply` | Move old `archived`/`superseded` notes to `vault/.archive/` (dry-run by default) |
| `brain export` | `--format {jsonl,json}`, `--output PATH`, `--include-inactive` | Export non-private memories to portable JSONL or JSON |
| `brain import` | `<PATH>`, `--format {auto,jsonl,server-memory,markdown}`, `--project` | Import from JSONL/JSON, `@modelcontextprotocol/server-memory`, or Markdown folder |
| `brain ui` | `--host`, `--port`, `--no-browser` | Launch the local browser Second Brain Explorer UI (loopback only) |
| `brain token` | — | Generate a secure random Bearer token for remote HTTP mode |

> **Optional Local Semantic Search:** Install `pip install "second-brain-mcp-server[semantic]"` and set `BRAIN_EMBEDDING_PROVIDER=local` to enable zero-API-key ONNX embeddings (`BAAI/bge-small-en-v1.5`) fused with BM25 via Reciprocal Rank Fusion (RRF).

---

## Multi-Device Sync & Backup (Cloud Drive / Syncthing / Any Git)

Because `vault/**/*.md` is plain Markdown and `data/brain.db` is a local derived index, you can sync your Second Brain across multiple computers in two easy ways:

### Option 1: Cloud Drive or Syncthing (OneDrive, Google Drive, Dropbox, iCloud, Syncthing)
Point `BRAIN_VAULT_DIR` at a synced folder while keeping `brain.db` strictly on each device's local disk:

```bash
uv run brain connect --vault-dir ~/OneDrive/SecondBrain/vault
```

When another device adds or edits a `.md` file in that folder, Second Brain automatically detects and indexes it on the next query. *(Never put `brain.db` inside a cloud-synced folder.)*

### Option 2: Any Private Git Provider (GitHub, GitLab, Gitea, Forgejo, Bitbucket)
The repository's `.gitignore` excludes `vault/**/*.md` and `.env` so your personal notes and settings are never pushed to a public repo. Set `BRAIN_BACKUP_REPO` in `.env` to any private Git URL:

```bash
# 1. Configure your private Git repo (GitHub, GitLab, Gitea, Bitbucket, SSH, etc.)
echo "BRAIN_BACKUP_REPO=git@gitlab.com:<your-username>/second-brain-vault.git" >> .env

# 2. One-way backup (commit + push)
uv run brain backup

# 3. Two-way multi-device sync (commit + pull --rebase + push + reindex)
uv run brain sync
```

You can schedule `brain sync` or `brain backup` via **Windows Task Scheduler** or **cron** (`0 */6 * * * cd ~/second-brain-mcp && uv run brain sync`).

---

## Optional: Remote Server (Raspberry Pi / Docker + Tailscale)

> [!WARNING]
> Do **not** expose port `8765` directly to the public internet over plain HTTP (`http://<public-ip>:8765`). The built-in server does not terminate TLS or enforce rate limiting. Always run remote mode inside **Tailscale / WireGuard** (zero open ports) or behind a **TLS + rate-limiting reverse proxy** (Caddy, Nginx, Cloudflare Tunnel).

To share one central brain across multiple machines:

1. Copy the project to your Raspberry Pi / server and install [Tailscale](https://tailscale.com/).
2. Generate a Bearer token and start the container:
   ```bash
   cp .env.example .env
   # Set BRAIN_AUTH_TOKEN in .env (generate with: uv run brain token)
   docker compose up -d --build
   ```
3. Point your IDEs on each device to the server:
   ```bash
   uv run brain connect --mode http --url "http://your-pi.tailnet.ts.net:8765/mcp" --token "YOUR_TOKEN"
   ```

---

## Security

- **Parameterized SQL & FTS5 Sanitization:** All database queries use bound parameters and FTS5 operator stripping (`build_fts_query`).
- **Safe YAML & Atomic Writes:** Frontmatter uses `yaml.safe_load`; writes use temp files + `os.replace`.
- **Credential Rejection:** `remember`, `update_memory`, and `supersede_memory` automatically reject common secrets (API keys, GitHub/Slack/Bearer tokens, PEM private keys) before writing to disk.
- **Private Memory Isolation:** Notes marked `visibility: private` are excluded from `recall`, `list_memories`, `get_project_context`, `read_memory`, `update_memory`, `supersede_memory`, and `forget_memory`.
- **Input Bounds:** Enforced caps on title (500 chars), summary (1,000 chars), and note body (100 KB).
- **Fail-Closed Remote HTTP & DNS Rebinding Protection:** Binding HTTP to a non-loopback host refuses to start without `BRAIN_AUTH_TOKEN` (validated via `hmac.compare_digest`); loopback HTTP enforces DNS rebinding protection.
- **Network Deployment Guidance:** Built-in HTTP uses plain HTTP without built-in TLS or rate limiting. For local machines, use the default `stdio` transport (no network listener). For remote servers, always place the server behind **Tailscale / WireGuard** or an **HTTPS + rate-limiting reverse proxy** (Caddy, Nginx, Cloudflare Tunnel) — never expose raw `http://<ip>:8765` to the public internet.

---

## License

[MIT](LICENSE)
