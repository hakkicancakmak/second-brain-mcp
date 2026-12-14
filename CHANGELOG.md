# Changelog

All notable changes to **Second Brain MCP** will be documented in this file.

## [0.3.0] - 2026-12-14

### Added
- **TDQS Grade-A MCP Tool Schemas & Annotations:** Added `Annotated[..., Field(description=...)]` to 100% of tool parameters across all 13 MCP tools, explicit `ToolAnnotations` (`read_only_hint`, `destructive_hint`, `idempotent_hint`, `open_world_hint`), and sibling-tool disambiguation + side-effect documentation.
- **Claude Code & Cursor Auto-Connect:** Extended `brain connect` auto-detection and configuration to Claude Code (`~/.claude.json` + `~/.claude/CLAUDE.md`) and Cursor (`~/.cursor/mcp.json` + `~/.cursor/rules/second-brain.mdc`).
- **Memory Lifecycle & Migration (`restore_memory`, `brain export`, `brain import`):** Added `restore_memory` MCP tool to reactivate archived/superseded notes, plus portable export/import supporting JSONL/JSON, Markdown folders, and `@modelcontextprotocol/server-memory` knowledge graphs.
- **Typed Graph Relations & Provenance (`relations`, `source_refs`):** Support typed edges (`fixes`, `causes`, `depends_on`, `contradicts`, `part_of`, `related_to`, `supersedes`) via frontmatter or `[[target|relation_type]]`, plus indexed `source_refs` file/PR/commit provenance.
- **Optional Local Semantic Hybrid Search (`[semantic]`):** Added zero-API-key `LocalOnnxEmbedder` (`fastembed`) with SQLite `content_hash` vector caching and BM25 + Cosine Reciprocal Rank Fusion (`RRF`).
- **Enhanced `brain_health` Diagnostics:** Added `orphan_ids` and `potential_duplicates` near-duplicate detection.

## [0.2.0] - 2026-12-09

### Changed
- **Universal Multilingual Search Engine:** Upgraded `text_utils` to `normalize_text()` with full Unicode NFKD diacritic stripping, European ligature/letter folding (`ß`, `ø`, `æ`, `œ`, `ł`, `đ`, `þ`) alongside Turkish (`İ/ı/ş/ğ/ç/ö/ü`), Unicode-aware tokenization for Cyrillic, Arabic, Greek, Hebrew, and Korean, and zero-dependency CJK (Chinese/Japanese) character segmentation. Kept `normalize_tr` as a backwards-compatible alias.
- **Collision-Free Non-Latin Slugs:** `slugify()` now generates deterministic `memory-<hash>` slugs for non-Latin titles (e.g., Japanese, Chinese, Russian, Arabic) instead of colliding on `memory.md`.
- **Globalized Rules, Skills & Docs:** Updated `ALWAYS_ON_RULE`, `LOCAL_SKILL_WRAPPER`, `memory-workflow`, `session-distill`, `SERVER_INSTRUCTIONS`, `selftest`, `README.md`, and architecture diagrams for global multilingual workflows.
- **Hybrid Interactive Graph UI (`open_brain_ui` + `brain ui`):** Added a lightweight self-contained Vanilla TS + `@modelcontextprotocol/ext-apps` Explorer UI (`ui://second-brain/explorer.html` with `aux_pane` & `global` entrypoints, plus loopback `brain ui` web server) to visualize notes, `[[wikilink]]` connections, and `supersedes` chains.

## [0.1.0] - 2026-12-07

### Added
- **Markdown-First Vault + Derived SQLite FTS5 Index:** Obsidian-compatible YAML frontmatter notes under `vault/` with WAL + `busy_timeout` + mmap SQLite indexing (~1 ms recall on 500 notes).
- **Turkish-Optimized Search:** Dedicated Turkish ASCII folding (`İ/ı/ş/ğ/ç/ö/ü`), weighted BM25 (`title > tags & keywords > summary > body`), bilingual Turkish↔English keyword recall, 1-hop `[[wikilink]]` graph expansion, project scoping, and abstention filtering.
- **8 Core MCP Tools:** `get_project_context`, `recall`, `list_memories`, `read_memory` (with lossless `max_chars`/`offset` pagination), `remember` (with duplicate guard), `update_memory`, `supersede_memory`, and `forget_memory`.
- **SEP-2640 (`io.modelcontextprotocol/skills`) + Live Skills Reload:** Native `skills/list` and `skills/get` alongside standard MCP `Resources` and `Prompts`.
- **Cross-Platform CLI (`brain`):** `serve` (`stdio` & Streamable HTTP), `connect` (`--ides auto` for Antigravity, VS Code 1.149+, and OpenCode with always-on rules), `doctor --smoke`, `reindex`, `search`, `backup` (`.env` `BRAIN_BACKUP_REPO` support), `prune`, and `token`.
- **Security Hardening:** Secret/credential rejection, `visibility: private` read/write isolation, input size caps, loopback DNS rebinding protection, and fail-closed non-loopback HTTP auth.
