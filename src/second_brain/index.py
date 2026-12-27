"""SQLite FTS5 + 4-way Hybrid RRF + Bi-Temporal & Multi-Hop Graph Index derived from the Markdown vault."""

from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .embeddings import cosine_similarity, reciprocal_rank_fusion
from .llm import LLMClient, NullLLMClient
from .models import (
    VALID_MEMORY_TYPES,
    Embedder,
    MemoryRecord,
    MemorySummary,
    MemoryType,
    NullEmbedder,
    SearchResult,
    Visibility,
)
from .text_utils import (
    build_fts_query,
    extract_words,
    has_word_prefix,
    normalize_tag,
    normalize_tags,
    normalize_text,
)
from .vault import MarkdownVault, normalize_relations, normalize_source_refs, utc_now_iso


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    raw = ts.strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = f"{raw}T00:00:00+00:00"
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _parse_iso_end(ts: str) -> datetime | None:
    """Parse an inclusive upper-bound date/timestamp (date-only extends to end of day)."""
    if not ts:
        return None
    raw = ts.strip()
    if len(raw) == 10 and raw[4] == "-" and raw[7] == "-":
        raw = f"{raw}T23:59:59+00:00"
    return _parse_iso(raw)


class MemoryIndex:
    """Derived SQLite FTS5 + semantic + multi-hop link graph index over a MarkdownVault."""

    def __init__(
        self,
        vault: MarkdownVault,
        db_path: Path,
        min_score: float = 0.15,
        embedder: Embedder | None = None,
        llm: LLMClient | None = None,
        sync_cooldown_sec: float = 0.0,
    ) -> None:
        self.vault = vault
        self.db_path = db_path
        self.min_score = min_score
        self.embedder = embedder or NullEmbedder()
        self.llm: LLMClient = llm or NullLLMClient()
        self.sync_cooldown_sec = sync_cooldown_sec
        self._last_vault_sig: tuple[int, int, int] | None = None
        self._last_sync_check: float = 0.0
        self._lock = threading.RLock()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = self._open_connection()
        self._init_db()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA temp_store=MEMORY")
        conn.execute("PRAGMA cache_size=-16000")
        conn.execute("PRAGMA mmap_size=67108864")
        return conn

    def checkpoint(self) -> dict[str, int]:
        """Truncate the SQLite WAL file cleanly back into the main database."""
        with self._lock:
            row = self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        return {
            "busy": int(row[0]) if row else 0,
            "log_frames": int(row[1]) if row else 0,
            "checkpointed_frames": int(row[2]) if row else 0,
        }

    def close(self) -> None:
        """Checkpoint WAL if healthy and close the persistent SQLite connection."""
        with self._lock:
            try:
                self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.Error:
                pass
            self._conn.close()

    def _vault_signature(self) -> tuple[int, int, int]:
        """Return (file_count, max_mtime_ns, total_bytes) using fast os.scandir."""
        count = 0
        max_mtime = 0
        total_bytes = 0
        stack = [str(self.vault.vault_dir)]
        while stack:
            current = stack.pop()
            try:
                with os.scandir(current) as it:
                    for entry in it:
                        name = entry.name
                        if name.startswith("."):
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif name.endswith(".md") and entry.is_file(follow_symlinks=False):
                            try:
                                st = entry.stat(follow_symlinks=False)
                            except OSError:
                                continue
                            count += 1
                            if st.st_mtime_ns > max_mtime:
                                max_mtime = st.st_mtime_ns
                            total_bytes += st.st_size
            except OSError:
                continue
        return (count, max_mtime, total_bytes)

    def maybe_sync_vault(self) -> None:
        """Sync the SQLite index if Markdown files on disk changed (with optional cooldown)."""
        now = time.monotonic()
        if (
            self.sync_cooldown_sec > 0.0
            and self._last_vault_sig is not None
            and (now - self._last_sync_check) < self.sync_cooldown_sec
        ):
            return
        self._last_sync_check = now
        sig = self._vault_signature()
        if self._last_vault_sig is None or sig != self._last_vault_sig:
            self.sync_vault()

    def _init_db(self) -> None:
        with self._lock, self._conn:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    project TEXT,
                    status TEXT NOT NULL,
                    supersedes TEXT,
                    visibility TEXT NOT NULL,
                    allow_cloud INTEGER NOT NULL DEFAULT 1,
                    valid_from TEXT NOT NULL DEFAULT '',
                    valid_until TEXT NOT NULL DEFAULT '',
                    expires_at TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL,
                    tags_json TEXT NOT NULL,
                    keywords_json TEXT NOT NULL,
                    links_json TEXT NOT NULL,
                    relations_json TEXT NOT NULL DEFAULT '[]',
                    source_refs_json TEXT NOT NULL DEFAULT '[]',
                    body TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    access_count INTEGER NOT NULL DEFAULT 0,
                    last_accessed_at TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_memories_status_vis_project_updated
                    ON memories (status, visibility, project, updated_at DESC);

                CREATE INDEX IF NOT EXISTS idx_memories_status_vis_type_updated
                    ON memories (status, visibility, memory_type, updated_at DESC);

                CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                    id UNINDEXED,
                    title,
                    tags,
                    keywords,
                    summary,
                    body,
                    tokenize='unicode61'
                );

                CREATE TABLE IF NOT EXISTS memory_links (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    relation_type TEXT NOT NULL DEFAULT 'link',
                    PRIMARY KEY (source_id, target_id)
                );

                CREATE INDEX IF NOT EXISTS idx_memory_links_target
                    ON memory_links (target_id);

                CREATE TABLE IF NOT EXISTS memory_embeddings (
                    id TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    vector_json TEXT NOT NULL,
                    content_hash TEXT NOT NULL
                );
                """
            )
            mem_cols = {
                row["name"] for row in self._conn.execute("PRAGMA table_info(memories)").fetchall()
            }
            migrations = [
                ("relations_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("source_refs_json", "TEXT NOT NULL DEFAULT '[]'"),
                ("allow_cloud", "INTEGER NOT NULL DEFAULT 1"),
                ("valid_from", "TEXT NOT NULL DEFAULT ''"),
                ("valid_until", "TEXT NOT NULL DEFAULT ''"),
                ("expires_at", "TEXT NOT NULL DEFAULT ''"),
                ("access_count", "INTEGER NOT NULL DEFAULT 0"),
                ("last_accessed_at", "TEXT NOT NULL DEFAULT ''"),
            ]
            for col_name, col_def in migrations:
                if col_name not in mem_cols:
                    self._conn.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")

            link_cols = {
                row["name"] for row in self._conn.execute("PRAGMA table_info(memory_links)").fetchall()
            }
            if "relation_type" not in link_cols:
                self._conn.execute(
                    "ALTER TABLE memory_links ADD COLUMN relation_type TEXT NOT NULL DEFAULT 'link'"
                )

    def _can_embed_record(self, rec: MemoryRecord) -> bool:
        if isinstance(self.embedder, NullEmbedder):
            return False
        if rec.visibility == "private":
            return False
        if bool(getattr(self.embedder, "is_cloud", False)) and not rec.allow_cloud:
            return False
        return True

    @staticmethod
    def _embedding_text(rec: MemoryRecord) -> str:
        header = f"Project: {rec.project or 'global'} | Type: {rec.memory_type}"
        return "\n".join(
            part
            for part in [
                header,
                rec.title,
                rec.summary,
                "Tags: " + ", ".join(rec.tags) if rec.tags else "",
                "Keywords: " + ", ".join(rec.keywords) if rec.keywords else "",
                rec.body,
            ]
            if part
        )

    def sync_vault(self) -> dict[str, int]:
        """Incrementally synchronize the SQLite index (and optional embeddings) with the Markdown vault."""
        records = self.vault.scan_all()
        by_id = {rec.id: rec for rec in records}

        added = 0
        updated = 0
        removed = 0
        embedded = 0

        with self._lock, self._conn:
            existing = {
                row["id"]: row["content_hash"]
                for row in self._conn.execute("SELECT id, content_hash FROM memories").fetchall()
            }

            for mem_id in list(existing.keys()):
                if mem_id not in by_id:
                    self._delete_in_tx(self._conn, mem_id)
                    removed += 1

            for mem_id, rec in by_id.items():
                if mem_id not in existing:
                    self._upsert_in_tx(self._conn, rec, embed_now=False)
                    added += 1
                elif existing[mem_id] != rec.content_hash:
                    self._upsert_in_tx(self._conn, rec, embed_now=False)
                    updated += 1

            # Sync embeddings in batch (respecting cloud privacy rules & model switches)
            if not isinstance(self.embedder, NullEmbedder):
                model_id = str(getattr(self.embedder, "model_name", "custom"))
                existing_embs = {
                    row["id"]: (row["model"], row["content_hash"])
                    for row in self._conn.execute(
                        "SELECT id, model, content_hash FROM memory_embeddings"
                    ).fetchall()
                }
                to_embed: list[MemoryRecord] = []
                for rec in records:
                    if not self._can_embed_record(rec):
                        if rec.id in existing_embs:
                            self._conn.execute("DELETE FROM memory_embeddings WHERE id = ?", (rec.id,))
                        continue
                    prev = existing_embs.get(rec.id)
                    if prev is None or prev[0] != model_id or prev[1] != rec.content_hash:
                        to_embed.append(rec)

                if to_embed:
                    texts = [self._embedding_text(r) for r in to_embed]
                    batch_fn = getattr(self.embedder, "embed_batch", None)
                    vectors: list[list[float]]
                    if callable(batch_fn):
                        vectors = batch_fn(texts)
                    else:
                        vectors = [self.embedder.embed_text(t) for t in texts]
                    for rec, vec in zip(to_embed, vectors):
                        if vec:
                            self._conn.execute(
                                """
                                INSERT INTO memory_embeddings (id, model, vector_json, content_hash)
                                VALUES (?, ?, ?, ?)
                                ON CONFLICT(id) DO UPDATE SET
                                    model=excluded.model,
                                    vector_json=excluded.vector_json,
                                    content_hash=excluded.content_hash
                                """,
                                (rec.id, model_id, json.dumps(vec), rec.content_hash),
                            )
                            embedded += 1

        # Keep WAL compact when it grows beyond 1 MB
        wal_path = Path(f"{self.db_path}-wal")
        if wal_path.exists():
            try:
                if wal_path.stat().st_size > 1_048_576:
                    self.checkpoint()
            except OSError:
                pass

        self._last_vault_sig = self._vault_signature()
        self._last_sync_check = time.monotonic()
        return {
            "added": added,
            "updated": updated,
            "removed": removed,
            "embedded": embedded,
            "total": len(by_id),
        }

    def _delete_in_tx(self, conn: sqlite3.Connection, mem_id: str) -> None:
        conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
        conn.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
        conn.execute("DELETE FROM memory_links WHERE source_id = ? OR target_id = ?", (mem_id, mem_id))
        conn.execute("DELETE FROM memory_embeddings WHERE id = ?", (mem_id,))

    def _upsert_in_tx(
        self,
        conn: sqlite3.Connection,
        rec: MemoryRecord,
        *,
        embed_now: bool = True,
    ) -> None:
        conn.execute(
            """
            INSERT INTO memories (
                id, title, memory_type, project, status, supersedes, visibility,
                allow_cloud, valid_from, valid_until, expires_at,
                summary, tags_json, keywords_json, links_json, relations_json, source_refs_json,
                body, created_at, updated_at, file_path, content_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title,
                memory_type=excluded.memory_type,
                project=excluded.project,
                status=excluded.status,
                supersedes=excluded.supersedes,
                visibility=excluded.visibility,
                allow_cloud=excluded.allow_cloud,
                valid_from=excluded.valid_from,
                valid_until=excluded.valid_until,
                expires_at=excluded.expires_at,
                summary=excluded.summary,
                tags_json=excluded.tags_json,
                keywords_json=excluded.keywords_json,
                links_json=excluded.links_json,
                relations_json=excluded.relations_json,
                source_refs_json=excluded.source_refs_json,
                body=excluded.body,
                created_at=excluded.created_at,
                updated_at=excluded.updated_at,
                file_path=excluded.file_path,
                content_hash=excluded.content_hash
            """,
            (
                rec.id,
                rec.title,
                rec.memory_type,
                rec.project,
                rec.status,
                rec.supersedes,
                rec.visibility,
                1 if rec.allow_cloud else 0,
                rec.valid_from,
                rec.valid_until,
                rec.expires_at,
                rec.summary,
                json.dumps(rec.tags, ensure_ascii=False),
                json.dumps(rec.keywords, ensure_ascii=False),
                json.dumps(rec.links, ensure_ascii=False),
                json.dumps(rec.relations, ensure_ascii=False),
                json.dumps(rec.source_refs, ensure_ascii=False),
                rec.body,
                rec.created_at,
                rec.updated_at,
                rec.file_path,
                rec.content_hash,
            ),
        )

        kw_and_refs = " ".join([*rec.keywords, *rec.source_refs])
        conn.execute("DELETE FROM memories_fts WHERE id = ?", (rec.id,))
        conn.execute(
            """
            INSERT INTO memories_fts (id, title, tags, keywords, summary, body)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                rec.id,
                normalize_text(rec.title),
                normalize_text(" ".join(rec.tags)),
                normalize_text(kw_and_refs),
                normalize_text(rec.summary),
                normalize_text(rec.body),
            ),
        )

        rel_type_by_target: dict[str, str] = {}
        for rel in rec.relations:
            t = rel.get("target", "").strip()
            rt = rel.get("type", "related_to").strip()
            if t and t not in rel_type_by_target:
                rel_type_by_target[t] = rt
        if rec.supersedes and rec.supersedes not in rel_type_by_target:
            rel_type_by_target[rec.supersedes] = "supersedes"

        conn.execute("DELETE FROM memory_links WHERE source_id = ?", (rec.id,))
        for target in rec.links:
            rtype = rel_type_by_target.get(target, "link")
            conn.execute(
                "INSERT OR IGNORE INTO memory_links (source_id, target_id, relation_type) VALUES (?, ?, ?)",
                (rec.id, target, rtype),
            )

        if embed_now and not isinstance(self.embedder, NullEmbedder):
            if not self._can_embed_record(rec):
                conn.execute("DELETE FROM memory_embeddings WHERE id = ?", (rec.id,))
            else:
                model_id = str(getattr(self.embedder, "model_name", "custom"))
                existing_emb = conn.execute(
                    "SELECT model, content_hash FROM memory_embeddings WHERE id = ?", (rec.id,)
                ).fetchone()
                if (
                    existing_emb is None
                    or existing_emb["model"] != model_id
                    or existing_emb["content_hash"] != rec.content_hash
                ):
                    vec = self.embedder.embed_text(self._embedding_text(rec))
                    if vec:
                        conn.execute(
                            """
                            INSERT INTO memory_embeddings (id, model, vector_json, content_hash)
                            VALUES (?, ?, ?, ?)
                            ON CONFLICT(id) DO UPDATE SET
                                model=excluded.model,
                                vector_json=excluded.vector_json,
                                content_hash=excluded.content_hash
                            """,
                            (rec.id, model_id, json.dumps(vec), rec.content_hash),
                        )

    def remember(
        self,
        title: str,
        content: str,
        memory_type: MemoryType = "note",
        summary: str = "",
        project: str | None = None,
        tags: list[str] | None = None,
        keywords: list[str] | None = None,
        links: list[str] | None = None,
        relations: list[dict[str, str]] | None = None,
        source_refs: list[str] | None = None,
        visibility: Visibility = "shared",
        allow_cloud: bool = True,
        valid_from: str = "",
        valid_until: str = "",
        expires_at: str = "",
        supersedes: str | None = None,
    ) -> MemoryRecord:
        """Create and index a new memory in the Markdown vault."""
        mem_id = self.vault.generate_id(memory_type, title)
        effective_allow_cloud = False if visibility == "private" else bool(allow_cloud)
        record = MemoryRecord(
            id=mem_id,
            title=title.strip(),
            memory_type=memory_type,
            body=content.strip(),
            summary=summary.strip(),
            project=project.strip() if project else None,
            status="active",
            supersedes=supersedes,
            visibility=visibility,
            allow_cloud=effective_allow_cloud,
            valid_from=(valid_from or "").strip(),
            valid_until=(valid_until or "").strip(),
            expires_at=(expires_at or "").strip(),
            tags=normalize_tags(tags),
            keywords=[k.strip() for k in (keywords or []) if k.strip()],
            links=[l.strip() for l in (links or []) if l.strip()],
            relations=normalize_relations(relations, self_id=mem_id),
            source_refs=normalize_source_refs(source_refs),
        )
        saved = self.vault.save_record(record)
        with self._lock, self._conn:
            self._upsert_in_tx(self._conn, saved)
        self._last_vault_sig = self._vault_signature()
        self._last_sync_check = time.monotonic()
        return saved

    def read_memory(self, memory_id: str, *, record_access: bool = True) -> MemoryRecord | None:
        """Load a full memory record by ID, updating SQLite access telemetry."""
        self.maybe_sync_vault()
        with self._lock:
            row = self._conn.execute(
                "SELECT file_path, access_count, last_accessed_at FROM memories WHERE id = ?",
                (memory_id,),
            ).fetchone()
        if not row:
            return None
        path = Path(row["file_path"])
        if not path.exists():
            return None
        rec = self.vault.read_file(path)
        acc = int(row["access_count"] or 0)
        last_acc = str(row["last_accessed_at"] or "")
        if record_access and rec.visibility != "private":
            now_iso = utc_now_iso()
            acc += 1
            last_acc = now_iso
            with self._lock, self._conn:
                self._conn.execute(
                    "UPDATE memories SET access_count = ?, last_accessed_at = ? WHERE id = ?",
                    (acc, last_acc, memory_id),
                )
        rec.access_count = acc
        rec.last_accessed_at = last_acc
        return rec

    def read_memories(
        self,
        memory_ids: list[str],
        *,
        max_chars_each: int = 4000,
    ) -> list[dict[str, Any]]:
        """Batch-read multiple non-private memories in a single token-budgeted call."""
        cap = max(200, min(max_chars_each, 50000))
        results: list[dict[str, Any]] = []
        seen: set[str] = set()
        for mid in memory_ids[:20]:
            cleaned = (mid or "").strip()
            if not cleaned or cleaned in seen:
                continue
            seen.add(cleaned)
            rec = self.read_memory(cleaned)
            if rec is None or rec.visibility == "private":
                results.append({"id": cleaned, "found": False})
                continue
            body_slice = rec.body[:cap]
            item: dict[str, Any] = {
                "id": rec.id,
                "found": True,
                "title": rec.title,
                "type": rec.memory_type,
                "project": rec.project,
                "status": rec.status,
                "summary": rec.summary,
                "tags": rec.tags,
                "relations": rec.relations,
                "source_refs": rec.source_refs,
                "updated_at": rec.updated_at,
                "body": body_slice,
            }
            if len(rec.body) > cap:
                item["truncated"] = True
                item["total_chars"] = len(rec.body)
            results.append(item)
        return results

    def update_memory(
        self,
        memory_id: str,
        *,
        title: str | None = None,
        content: str | None = None,
        append_content: str | None = None,
        summary: str | None = None,
        memory_type: str | None = None,
        project: str | None = None,
        tags: list[str] | None = None,
        keywords: list[str] | None = None,
        links: list[str] | None = None,
        relations: list[dict[str, str]] | None = None,
        source_refs: list[str] | None = None,
        allow_cloud: bool | None = None,
        valid_from: str | None = None,
        valid_until: str | None = None,
        expires_at: str | None = None,
    ) -> MemoryRecord:
        """Update an existing non-archived memory in-place in Markdown and SQLite."""
        if memory_type is not None and memory_type not in VALID_MEMORY_TYPES:
            raise ValueError(
                f"Invalid memory_type '{memory_type}'. Valid: {', '.join(VALID_MEMORY_TYPES)}"
            )
        rec = self.read_memory(memory_id, record_access=False)
        if rec is None:
            raise ValueError(f"Memory not found: {memory_id}")
        if rec.status == "archived":
            raise ValueError(f"Cannot update archived memory: {memory_id}")

        old_path = Path(rec.file_path) if rec.file_path else None
        if title is not None and title.strip():
            rec.title = title.strip()
        if content is not None:
            rec.body = content.strip()
        elif append_content is not None and append_content.strip():
            rec.body = f"{rec.body}\n\n{append_content.strip()}".strip()
        if summary is not None:
            rec.summary = summary.strip()
        if memory_type is not None and memory_type != rec.memory_type:
            rec.memory_type = memory_type  # type: ignore[assignment]
            rec.file_path = str(self.vault.path_for(rec.memory_type, rec.id))
        if project is not None:
            rec.project = project.strip() or None
        if tags is not None:
            rec.tags = normalize_tags(tags)
        if keywords is not None:
            rec.keywords = [k.strip() for k in keywords if k.strip()]
        if links is not None:
            rec.links = [l.strip() for l in links if l.strip()]
        if relations is not None:
            rec.relations = normalize_relations(relations, self_id=rec.id)
        if source_refs is not None:
            rec.source_refs = normalize_source_refs(source_refs)
        if allow_cloud is not None:
            rec.allow_cloud = False if rec.visibility == "private" else bool(allow_cloud)
        if valid_from is not None:
            rec.valid_from = valid_from.strip()
        if valid_until is not None:
            rec.valid_until = valid_until.strip()
        if expires_at is not None:
            rec.expires_at = expires_at.strip()

        saved = self.vault.save_record(rec)
        new_path = Path(saved.file_path)
        if old_path is not None and old_path != new_path and old_path.exists():
            old_path.unlink(missing_ok=True)
        with self._lock, self._conn:
            self._upsert_in_tx(self._conn, saved)
        self._last_vault_sig = self._vault_signature()
        self._last_sync_check = time.monotonic()
        return saved

    def supersede_memory(
        self,
        old_id: str,
        title: str,
        content: str,
        summary: str = "",
        tags: list[str] | None = None,
        keywords: list[str] | None = None,
    ) -> MemoryRecord:
        """Replace an outdated memory with a new one and mark the old one superseded (closing valid_until)."""
        old_rec = self.read_memory(old_id, record_access=False)
        if old_rec is None:
            raise ValueError(f"Memory not found: {old_id}")

        now_iso = utc_now_iso()
        old_rec.status = "superseded"
        if not old_rec.valid_until:
            old_rec.valid_until = now_iso
        updated_old = self.vault.save_record(old_rec)

        merged_tags = tags if tags is not None else old_rec.tags
        merged_keywords = keywords if keywords is not None else old_rec.keywords

        new_rec = self.remember(
            title=title,
            content=content,
            memory_type=old_rec.memory_type,
            summary=summary,
            project=old_rec.project,
            tags=merged_tags,
            keywords=merged_keywords,
            links=[old_id],
            relations=[{"target": old_id, "type": "supersedes"}],
            source_refs=old_rec.source_refs,
            visibility=old_rec.visibility,
            allow_cloud=old_rec.allow_cloud,
            valid_from=now_iso,
            supersedes=old_id,
        )

        with self._lock, self._conn:
            self._upsert_in_tx(self._conn, updated_old)
            self._upsert_in_tx(self._conn, new_rec)
        self._last_vault_sig = self._vault_signature()
        self._last_sync_check = time.monotonic()
        return new_rec

    def merge_memories(
        self,
        source_ids: list[str],
        *,
        title: str,
        content: str,
        summary: str = "",
        memory_type: MemoryType | None = None,
        project: str | None = None,
        tags: list[str] | None = None,
        keywords: list[str] | None = None,
    ) -> dict[str, Any]:
        """Atomically consolidate 2+ non-private memories into one canonical note and archive sources."""
        unique_ids: list[str] = []
        for sid in source_ids:
            cleaned = (sid or "").strip()
            if cleaned and cleaned not in unique_ids:
                unique_ids.append(cleaned)
        if len(unique_ids) < 2:
            raise ValueError("merge_memories requires at least 2 distinct source_ids.")

        sources: list[MemoryRecord] = []
        for sid in unique_ids:
            rec = self.read_memory(sid, record_access=False)
            if rec is None or rec.visibility == "private":
                raise ValueError(f"Source memory not found or private: {sid}")
            sources.append(rec)

        merged_type: MemoryType = memory_type or sources[0].memory_type
        merged_project = project if project is not None else sources[0].project
        merged_allow_cloud = all(s.allow_cloud for s in sources)

        all_tags: list[str] = list(tags) if tags is not None else []
        all_kws: list[str] = list(keywords) if keywords is not None else []
        all_links: list[str] = []
        all_rels: list[dict[str, str]] = []
        all_refs: list[str] = []
        source_set = set(unique_ids)

        for s in sources:
            if tags is None:
                all_tags.extend(s.tags)
            if keywords is None:
                for kw in s.keywords:
                    if kw not in all_kws:
                        all_kws.append(kw)
            for l in s.links:
                if l not in source_set and l not in all_links:
                    all_links.append(l)
            for rel in s.relations:
                if rel.get("target") not in source_set:
                    all_rels.append(rel)
            all_refs.extend(s.source_refs)

        canonical = self.remember(
            title=title,
            content=content,
            memory_type=merged_type,
            summary=summary,
            project=merged_project,
            tags=normalize_tags(all_tags),
            keywords=all_kws[:12],
            links=all_links,
            relations=all_rels,
            source_refs=normalize_source_refs(all_refs),
            allow_cloud=merged_allow_cloud,
        )

        # Redirect incoming links from other active memories pointing to any merged source
        redirected = 0
        with self._lock:
            placeholders = ",".join("?" for _ in unique_ids)
            inbound_rows = self._conn.execute(
                f"""
                SELECT DISTINCT source_id
                FROM memory_links
                WHERE target_id IN ({placeholders})
                  AND source_id NOT IN ({placeholders})
                """,
                [*unique_ids, *unique_ids],
            ).fetchall()

        for row in inbound_rows:
            src_id = str(row["source_id"])
            if src_id == canonical.id:
                continue
            other = self.read_memory(src_id, record_access=False)
            if other is None or other.status != "active" or other.visibility == "private":
                continue
            new_links = [canonical.id if l in source_set else l for l in other.links]
            new_rels = [
                {"target": canonical.id if r.get("target") in source_set else r["target"], "type": r["type"]}
                for r in other.relations
            ]
            self.update_memory(src_id, links=new_links, relations=new_rels)
            redirected += 1

        archived_ids: list[str] = []
        for s in sources:
            if s.id != canonical.id:
                self.forget_memory(s.id, reason=f"Merged into {canonical.id}")
                archived_ids.append(s.id)

        return {
            "merged": True,
            "canonical_id": canonical.id,
            "archived_ids": archived_ids,
            "redirected_inbound": redirected,
        }

    def forget_memory(self, memory_id: str, reason: str = "") -> MemoryRecord:
        """Archive a memory safely in Markdown and index (non-destructive)."""
        rec = self.read_memory(memory_id, record_access=False)
        if rec is None:
            raise ValueError(f"Memory not found: {memory_id}")
        rec.status = "archived"
        if reason.strip():
            rec.body = f"{rec.body}\n\n---\n_Archived reason: {reason.strip()}_".strip()
        saved = self.vault.save_record(rec)
        with self._lock, self._conn:
            self._upsert_in_tx(self._conn, saved)
        self._last_vault_sig = self._vault_signature()
        self._last_sync_check = time.monotonic()
        return saved

    def restore_memory(self, memory_id: str) -> tuple[MemoryRecord, bool]:
        """Restore an archived or superseded memory back to active status."""
        rec = self.read_memory(memory_id, record_access=False)
        if rec is None:
            raise ValueError(f"Memory not found: {memory_id}")
        if rec.status == "active":
            return rec, True
        rec.status = "active"
        saved = self.vault.save_record(rec)
        with self._lock, self._conn:
            self._upsert_in_tx(self._conn, saved)
        self._last_vault_sig = self._vault_signature()
        self._last_sync_check = time.monotonic()
        return saved, False

    def handoff_session(
        self,
        *,
        project: str,
        branch: str,
        summary: str,
        decisions: list[str] | None = None,
        blockers: list[str] | None = None,
        abandoned_paths: list[str] | None = None,
        next_steps: list[str] | None = None,
        ttl_days: int = 30,
    ) -> MemoryRecord:
        """Create or update a branch-aware coding session handoff note (Engram / ByteRover pattern)."""
        proj = project.strip()
        br = branch.strip() or "main"
        title = f"Session Handoff: {proj} ({br})"
        sections = [f"### Branch `{br}` Summary\n{summary.strip()}"]
        if decisions:
            sections.append("### Decisions Taken\n" + "\n".join(f"- {d}" for d in decisions))
        if blockers:
            sections.append("### Active Blockers\n" + "\n".join(f"- {b}" for b in blockers))
        if abandoned_paths:
            sections.append("### Abandoned Paths (Do Not Repeat)\n" + "\n".join(f"- {a}" for a in abandoned_paths))
        if next_steps:
            sections.append("### Next Steps\n" + "\n".join(f"- {n}" for n in next_steps))
        body = "\n\n".join(sections)
        expires = (
            (datetime.now(timezone.utc) + timedelta(days=max(1, ttl_days)))
            .replace(microsecond=0)
            .isoformat()
            .replace("+00:00", "Z")
        )
        existing = self.find_duplicate(title=title, project=proj, memory_type="note")
        if existing is not None:
            return self.update_memory(
                existing.id,
                content=body,
                summary=summary.strip()[:240],
                expires_at=expires,
            )
        return self.remember(
            title=title,
            content=body,
            memory_type="note",
            summary=summary.strip()[:240],
            project=proj,
            tags=["handoff", "session"],
            keywords=["handoff", "session", proj, br, "blockers", "next steps"],
            expires_at=expires,
        )

    def list_projects(self) -> list[dict[str, Any]]:
        """List all projects with active memory counts for MCP Resources and UI."""
        self.maybe_sync_vault()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT COALESCE(project, 'global') AS proj, COUNT(*) AS cnt, MAX(updated_at) AS last_upd
                FROM memories
                WHERE status = 'active' AND visibility != 'private'
                GROUP BY LOWER(COALESCE(project, 'global'))
                ORDER BY cnt DESC, proj ASC
                """
            ).fetchall()
        return [
            {"project": str(r["proj"]), "active_count": int(r["cnt"]), "last_updated": str(r["last_upd"])}
            for r in rows
        ]

    def list_memories(
        self,
        project: str | None = None,
        memory_type: str | None = None,
        include_superseded: bool = False,
        since: str | None = None,
        until: str | None = None,
        include_expired: bool = False,
        limit: int = 20,
    ) -> list[MemorySummary]:
        """List recent non-private memories with case-insensitive project, type, and date filters."""
        self.maybe_sync_vault()
        clauses = ["visibility != 'private'", "status != 'archived'"]
        params: list[object] = []
        if not include_superseded:
            clauses.append("status = 'active'")
        if not include_expired:
            clauses.append("(expires_at = '' OR expires_at > ?)")
            params.append(utc_now_iso())
        if project:
            clauses.append("LOWER(project) = LOWER(?)")
            params.append(project.strip())
        if memory_type:
            clauses.append("memory_type = ?")
            params.append(memory_type)
        since_dt = _parse_iso(since or "")
        until_dt = _parse_iso_end(until or "")
        if since_dt is not None:
            clauses.append("updated_at >= ?")
            params.append(since_dt.isoformat().replace("+00:00", "Z"))
        if until_dt is not None:
            clauses.append("updated_at <= ?")
            params.append(until_dt.isoformat().replace("+00:00", "Z"))
        params.append(limit)

        where_sql = " AND ".join(clauses)
        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, title, memory_type, project, status, summary, tags_json, updated_at
                FROM memories
                WHERE {where_sql}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

        return [
            MemorySummary(
                id=row["id"],
                title=row["title"],
                memory_type=row["memory_type"],
                project=row["project"],
                status=row["status"],
                summary=row["summary"],
                tags=json.loads(row["tags_json"]),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def timeline(
        self,
        *,
        anchor_id: str | None = None,
        project: str | None = None,
        window_days: int = 14,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Return chronological memory window around an anchor memory or recent activity."""
        self.maybe_sync_vault()
        anchor_dt = datetime.now(timezone.utc)
        eff_project = project
        if anchor_id:
            rec = self.read_memory(anchor_id, record_access=False)
            if rec is None or rec.visibility == "private":
                return {"error": f"Anchor memory not found: {anchor_id}", "entries": []}
            parsed = _parse_iso(rec.updated_at or rec.created_at)
            if parsed is not None:
                anchor_dt = parsed
            if eff_project is None and rec.project:
                eff_project = rec.project

        half = timedelta(days=max(1, min(window_days, 365)))
        start_iso = (anchor_dt - half).isoformat().replace("+00:00", "Z")
        end_iso = (anchor_dt + half).isoformat().replace("+00:00", "Z")

        clauses = ["visibility != 'private'", "status != 'archived'", "updated_at >= ?", "updated_at <= ?"]
        params: list[object] = [start_iso, end_iso]
        if eff_project:
            clauses.append("(LOWER(project) = LOWER(?) OR project IS NULL)")
            params.append(eff_project.strip())
        params.append(max(1, min(limit, 50)))

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, title, memory_type, project, status, summary, updated_at
                FROM memories
                WHERE {' AND '.join(clauses)}
                ORDER BY updated_at ASC
                LIMIT ?
                """,
                params,
            ).fetchall()

        return {
            "anchor_id": anchor_id,
            "project": eff_project,
            "window": {"start": start_iso, "end": end_iso},
            "count": len(rows),
            "entries": [
                {
                    "id": str(r["id"]),
                    "title": str(r["title"]),
                    "type": str(r["memory_type"]),
                    "project": r["project"],
                    "status": str(r["status"]),
                    "summary": str(r["summary"]),
                    "updated_at": str(r["updated_at"]),
                    "is_anchor": bool(anchor_id and str(r["id"]) == anchor_id),
                }
                for r in rows
            ],
        }

    def get_project_context(self, project: str, limit: int = 12) -> list[MemorySummary]:
        """Return concise active context for a project (case-insensitive) plus global preferences."""
        self.maybe_sync_vault()
        now_iso = utc_now_iso()
        proj_clean = project.strip()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, title, memory_type, project, status, summary, tags_json, updated_at
                FROM memories
                WHERE status = 'active'
                  AND visibility != 'private'
                  AND (expires_at = '' OR expires_at > :now_iso)
                  AND (
                    LOWER(project) = LOWER(:project)
                    OR (project IS NULL AND memory_type = 'preference')
                  )
                ORDER BY
                  CASE
                    WHEN LOWER(project) = LOWER(:project) AND memory_type = 'project' THEN 0
                    WHEN LOWER(project) = LOWER(:project) AND memory_type = 'decision' THEN 1
                    WHEN LOWER(project) = LOWER(:project) AND memory_type = 'pattern' THEN 2
                    WHEN project IS NULL AND memory_type = 'preference' THEN 3
                    WHEN LOWER(project) = LOWER(:project) AND memory_type = 'preference' THEN 4
                    WHEN LOWER(project) = LOWER(:project) AND memory_type IN ('bugfix', 'note') THEN 5
                    ELSE 6
                  END,
                  updated_at DESC
                LIMIT :limit
                """,
                {"project": proj_clean, "limit": limit, "now_iso": now_iso},
            ).fetchall()

        return [
            MemorySummary(
                id=row["id"],
                title=row["title"],
                memory_type=row["memory_type"],
                project=row["project"],
                status=row["status"],
                summary=row["summary"],
                tags=json.loads(row["tags_json"]),
                updated_at=row["updated_at"],
            )
            for row in rows
        ]

    def _related_ids(self, conn: sqlite3.Connection, mem_id: str) -> list[str]:
        rows = conn.execute(
            """
            SELECT DISTINCT other_id FROM (
                SELECT target_id AS other_id FROM memory_links WHERE source_id = ?
                UNION
                SELECT source_id AS other_id FROM memory_links WHERE target_id = ?
            ) rel
            JOIN memories m ON m.id = rel.other_id
            WHERE m.status != 'archived' AND m.visibility != 'private'
            LIMIT 5
            """,
            (mem_id, mem_id),
        ).fetchall()
        return [r["other_id"] for r in rows]

    def get_related_ids(self, mem_id: str) -> list[str]:
        """Thread-safe lookup of non-private 1-hop connected memory IDs."""
        with self._lock:
            return self._related_ids(self._conn, mem_id)

    def traverse_graph(
        self,
        memory_id: str,
        *,
        depth: int = 2,
        relation_types: list[str] | None = None,
        include_inactive: bool = False,
        max_nodes: int = 40,
    ) -> dict[str, Any]:
        """Multi-hop BFS graph traversal starting from `memory_id` with optional relation_type filtering."""
        self.maybe_sync_vault()
        max_depth = max(1, min(depth, 3))
        allowed_rels = {r.strip().lower() for r in (relation_types or []) if r.strip()}

        start_rec = self.read_memory(memory_id, record_access=False)
        if start_rec is None or start_rec.visibility == "private":
            return {"root_id": memory_id, "found": False, "nodes": [], "edges": []}

        visited_depth: dict[str, int] = {memory_id: 0}
        queue: deque[tuple[str, int]] = deque([(memory_id, 0)])
        edges_seen: set[tuple[str, str, str]] = set()
        edges: list[dict[str, str]] = []

        with self._lock:
            while queue and len(visited_depth) < max_nodes:
                cur_id, cur_d = queue.popleft()
                if cur_d >= max_depth:
                    continue
                rows = self._conn.execute(
                    """
                    SELECT source_id, target_id, relation_type
                    FROM memory_links
                    WHERE source_id = ? OR target_id = ?
                    """,
                    (cur_id, cur_id),
                ).fetchall()
                for row in rows:
                    src = str(row["source_id"])
                    dst = str(row["target_id"])
                    rtype = str(row["relation_type"] or "link")
                    if allowed_rels and rtype.lower() not in allowed_rels:
                        continue
                    nxt = dst if src == cur_id else src
                    meta_row = self._conn.execute(
                        "SELECT status, visibility FROM memories WHERE id = ?",
                        (nxt,),
                    ).fetchone()
                    if meta_row is None or meta_row["visibility"] == "private":
                        continue
                    if not include_inactive and meta_row["status"] != "active":
                        continue
                    edge_key = (src, dst, rtype)
                    if edge_key not in edges_seen:
                        edges_seen.add(edge_key)
                        edges.append({"source": src, "target": dst, "relation_type": rtype})
                    if nxt not in visited_depth and len(visited_depth) < max_nodes:
                        visited_depth[nxt] = cur_d + 1
                        queue.append((nxt, cur_d + 1))

            nodes: list[dict[str, Any]] = []
            for nid, hop in sorted(visited_depth.items(), key=lambda pair: (pair[1], pair[0])):
                nrow = self._conn.execute(
                    "SELECT id, title, memory_type, project, status, summary, updated_at FROM memories WHERE id = ?",
                    (nid,),
                ).fetchone()
                if nrow:
                    nodes.append(
                        {
                            "id": str(nrow["id"]),
                            "title": str(nrow["title"]),
                            "type": str(nrow["memory_type"]),
                            "project": nrow["project"],
                            "status": str(nrow["status"]),
                            "summary": str(nrow["summary"]),
                            "hop": hop,
                        }
                    )

        return {
            "root_id": memory_id,
            "found": True,
            "depth": max_depth,
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": edges,
        }

    def _matches_temporal_row(
        self,
        row: sqlite3.Row,
        *,
        since_dt: datetime | None,
        until_dt: datetime | None,
        as_of_dt: datetime | None,
    ) -> bool:
        if since_dt is not None:
            upd = _parse_iso(str(row["updated_at"] or ""))
            if upd is None or upd < since_dt:
                return False
        if until_dt is not None:
            upd = _parse_iso(str(row["updated_at"] or ""))
            if upd is None or upd > until_dt:
                return False
        if as_of_dt is not None:
            created = _parse_iso(str(row["created_at"] or ""))
            v_from = _parse_iso(str(row["valid_from"] or "")) or created
            v_until = _parse_iso(str(row["valid_until"] or ""))
            if v_from is not None and v_from > as_of_dt:
                return False
            if v_until is not None and v_until <= as_of_dt:
                return False
        return True

    def _lexical_recall(
        self,
        query: str,
        *,
        project: str | None = None,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        include_superseded: bool = False,
        since: str | None = None,
        until: str | None = None,
        as_of: str | None = None,
        include_expired: bool = False,
        limit: int = 20,
    ) -> list[SearchResult]:
        fts_expr, tokens = build_fts_query(query)
        if not fts_expr:
            return []

        now = datetime.now(timezone.utc)
        now_iso = utc_now_iso()
        since_dt = _parse_iso(since or "")
        until_dt = _parse_iso_end(until or "")
        as_of_dt = _parse_iso(as_of or "")

        where_clauses = ["m.visibility != 'private'", "m.status != 'archived'"]
        params: list[object] = [fts_expr]

        if not include_superseded and as_of_dt is None:
            where_clauses.append("m.status = 'active'")
        if not include_expired and as_of_dt is None:
            where_clauses.append("(m.expires_at = '' OR m.expires_at > ?)")
            params.append(now_iso)
        if project:
            where_clauses.append("(LOWER(m.project) = LOWER(?) OR m.project IS NULL)")
            params.append(project.strip())
        if memory_type:
            where_clauses.append("m.memory_type = ?")
            params.append(memory_type)

        where_sql = " AND ".join(where_clauses)
        sql = f"""
            SELECT
                m.id, m.title, m.memory_type, m.project, m.summary,
                m.tags_json, m.created_at, m.updated_at, m.valid_from, m.valid_until,
                m.access_count, m.last_accessed_at,
                memories_fts.title AS fts_title,
                memories_fts.tags AS fts_tags,
                memories_fts.keywords AS fts_keywords,
                memories_fts.summary AS fts_summary,
                memories_fts.body AS fts_body,
                bm25(memories_fts, 0.0, 10.0, 6.0, 6.0, 4.0, 1.0) AS raw_bm25
            FROM memories_fts
            JOIN memories m ON m.id = memories_fts.id
            WHERE memories_fts MATCH ?
              AND {where_sql}
            ORDER BY raw_bm25 ASC
            LIMIT ?
        """
        params.append(max(limit * 5, 30))

        required_tags = {
            normalize_text(normalize_tag(t))
            for t in (tags or [])
            if normalize_tag(t)
        }
        proj_lower = project.strip().lower() if project else None
        scored: list[SearchResult] = []

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            for row in rows:
                if not self._matches_temporal_row(
                    row, since_dt=since_dt, until_dt=until_dt, as_of_dt=as_of_dt
                ):
                    continue
                row_tags = json.loads(row["tags_json"])
                if required_tags:
                    norm_row_tags = {
                        normalize_text(normalize_tag(t))
                        for t in row_tags
                        if normalize_tag(t)
                    }
                    if not required_tags.issubset(norm_row_tags):
                        continue

                bm25_pos = max(0.0, -float(row["raw_bm25"]))
                title_words = extract_words(row["fts_title"])
                tags_kw_words = extract_words(f"{row['fts_tags']} {row['fts_keywords']}")
                summary_words = extract_words(row["fts_summary"])
                body_words = extract_words(row["fts_body"])
                all_words = title_words | tags_kw_words | summary_words | body_words

                matched_tokens = sum(1 for tok in tokens if has_word_prefix(all_words, tok))
                coverage = matched_tokens / len(tokens)
                field_hits = sum(
                    max(
                        1.00 * has_word_prefix(title_words, tok),
                        0.80 * has_word_prefix(tags_kw_words, tok),
                        0.60 * has_word_prefix(summary_words, tok),
                        0.35 * has_word_prefix(body_words, tok),
                    )
                    for tok in tokens
                ) / len(tokens)

                bm25_norm = bm25_pos / (bm25_pos + 5.0)
                score = (0.45 * bm25_norm + 0.55 * field_hits) * (0.4 + 0.6 * coverage)

                # Abstention guard: dampen spurious single-token hits on long 4+ word queries
                # when that single token doesn't appear in the note title.
                if len(tokens) >= 4 and matched_tokens <= 1:
                    title_matched = any(has_word_prefix(title_words, tok) for tok in tokens)
                    if not title_matched:
                        score *= 0.60

                if proj_lower and (row["project"] or "").lower() == proj_lower:
                    score *= 1.35

                # Salience boost from access telemetry + gentle recency decay for ephemeral types
                acc_count = int(row["access_count"] or 0)
                if acc_count > 0:
                    score *= 1.0 + min(0.12, 0.03 * math.log1p(acc_count))

                if row["memory_type"] in ("bugfix", "note"):
                    dt = _parse_iso(row["updated_at"])
                    if dt is not None:
                        days = max(0.0, (now - dt).total_seconds() / 86400.0)
                        score *= 0.85 + 0.15 * math.exp(-days / 90.0)

                if score < self.min_score:
                    continue

                scored.append(
                    SearchResult(
                        id=row["id"],
                        title=row["title"],
                        memory_type=row["memory_type"],
                        project=row["project"],
                        summary=row["summary"],
                        tags=row_tags,
                        score=round(score, 4),
                        updated_at=row["updated_at"],
                        related_ids=self._related_ids(self._conn, row["id"]),
                    )
                )

        scored.sort(key=lambda r: r.score, reverse=True)
        return scored

    def _deep_rerank_and_expand(
        self,
        query: str,
        candidates: list[SearchResult],
        *,
        project: str | None = None,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        include_superseded: bool = False,
        since: str | None = None,
        until: str | None = None,
        as_of: str | None = None,
        limit: int = 5,
    ) -> list[SearchResult]:
        """QMD/Hindsight-inspired query expansion + lightweight LLM rerank (strictly privacy-aware)."""
        if not self.llm.available():
            return candidates[:limit]

        # Step 1: Bilingual query expansion to bridge phrasing gaps
        expanded_terms: list[str] = []
        try:
            exp_data = self.llm.generate_json(
                prompt=(
                    f"Query: {query}\n"
                    "Generate 3 short bilingual (English + Turkish) keyword search phrases that capture "
                    "the exact concepts and synonyms of this query. Return JSON: {\"queries\": [\"...\"]}."
                ),
                profile="fast",
                max_tokens=256,
            )
            if isinstance(exp_data, dict) and isinstance(exp_data.get("queries"), list):
                expanded_terms = [str(q).strip() for q in exp_data["queries"][:3] if str(q).strip()]
        except Exception:
            expanded_terms = []

        merged_map: dict[str, SearchResult] = {c.id: c for c in candidates}
        extra_lists: list[list[str]] = [[c.id for c in candidates]]
        for eq in expanded_terms:
            sub_hits = self._lexical_recall(
                eq,
                project=project,
                memory_type=memory_type,
                tags=tags,
                include_superseded=include_superseded,
                since=since,
                until=until,
                as_of=as_of,
                limit=10,
            )
            extra_lists.append([h.id for h in sub_hits])
            for h in sub_hits:
                if h.id not in merged_map:
                    merged_map[h.id] = h

        if len(extra_lists) > 1:
            weights = [1.5] + [0.65] * (len(extra_lists) - 1)
            fused_scores = reciprocal_rank_fusion(extra_lists, weights=weights)
            pool = sorted(
                merged_map.values(),
                key=lambda r: (fused_scores.get(r.id, 0.0), r.score),
                reverse=True,
            )[:15]
        else:
            pool = list(merged_map.values())[:15]

        if len(pool) <= 1:
            return pool[:limit]

        # Step 2: Filter out allow_cloud=False notes before sending snippets to a cloud LLM
        cloud_safe: list[SearchResult] = []
        local_only_locked: list[SearchResult] = []
        is_cloud_llm = bool(getattr(self.llm, "is_cloud", False))
        with self._lock:
            for item in pool:
                if is_cloud_llm:
                    row = self._conn.execute(
                        "SELECT allow_cloud FROM memories WHERE id = ?", (item.id,)
                    ).fetchone()
                    if row and int(row["allow_cloud"]) == 0:
                        local_only_locked.append(item)
                        continue
                cloud_safe.append(item)

        if len(cloud_safe) <= 1:
            return pool[:limit]

        try:
            cand_lines = [
                f"- id={c.id} | type={c.memory_type} | project={c.project or 'global'} | title={c.title} | summary={c.summary[:220]}"
                for c in cloud_safe
            ]
            rr_data = self.llm.generate_json(
                prompt=(
                    f"User query: {query}\n\n"
                    "Rank the most relevant memories from most relevant to least relevant. "
                    "Omit memories that are clearly irrelevant.\n"
                    "Candidates:\n"
                    + "\n".join(cand_lines)
                    + '\n\nReturn JSON: {"ranked_ids": ["id1", "id2", ...]}'
                ),
                profile="fast",
                max_tokens=512,
            )
            if isinstance(rr_data, dict) and isinstance(rr_data.get("ranked_ids"), list):
                ranked_ids = [str(x).strip() for x in rr_data["ranked_ids"]]
                safe_by_id = {c.id: c for c in cloud_safe}
                reranked: list[SearchResult] = []
                used: set[str] = set()
                for rid in ranked_ids:
                    if rid in safe_by_id and rid not in used:
                        reranked.append(safe_by_id[rid])
                        used.add(rid)
                # Preserve high-scoring local-only notes at their original relative positions
                if local_only_locked:
                    combined_ids = [c.id for c in reranked]
                    orig_pos = {c.id: i for i, c in enumerate(pool)}
                    for lo in local_only_locked:
                        ins_at = min(orig_pos.get(lo.id, len(reranked)), len(reranked))
                        reranked.insert(ins_at, lo)
                if reranked:
                    return reranked[:limit]
        except Exception:
            pass

        return pool[:limit]

    def recall(
        self,
        query: str,
        project: str | None = None,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        include_superseded: bool = False,
        since: str | None = None,
        until: str | None = None,
        as_of: str | None = None,
        include_expired: bool = False,
        deep: bool = False,
        limit: int = 5,
    ) -> list[SearchResult]:
        """4-Way Hybrid RRF (BM25 + Semantic + Graph + Salience) with temporal filters & optional deep rerank."""
        self.maybe_sync_vault()
        scored = self._lexical_recall(
            query,
            project=project,
            memory_type=memory_type,
            tags=tags,
            include_superseded=include_superseded,
            since=since,
            until=until,
            as_of=as_of,
            include_expired=include_expired,
            limit=max(limit * 3, 15),
        )

        # Optional 4-Way Hybrid RRF when an Embedder is configured.
        if not isinstance(self.embedder, NullEmbedder):
            embed_query_fn = getattr(self.embedder, "embed_query", self.embedder.embed_text)
            query_vec = embed_query_fn(query)
            if query_vec:
                now_iso = utc_now_iso()
                since_dt = _parse_iso(since or "")
                until_dt = _parse_iso_end(until or "")
                as_of_dt = _parse_iso(as_of or "")
                proj_lower = project.strip().lower() if project else None
                required_tags = {
                    normalize_text(normalize_tag(t))
                    for t in (tags or [])
                    if normalize_tag(t)
                }

                sem_where = ["m.visibility != 'private'", "m.status != 'archived'"]
                sem_params: list[object] = []
                if not include_superseded and as_of_dt is None:
                    sem_where.append("m.status = 'active'")
                if not include_expired and as_of_dt is None:
                    sem_where.append("(m.expires_at = '' OR m.expires_at > ?)")
                    sem_params.append(now_iso)
                if project:
                    sem_where.append("(LOWER(m.project) = LOWER(?) OR m.project IS NULL)")
                    sem_params.append(project.strip())
                if memory_type:
                    sem_where.append("m.memory_type = ?")
                    sem_params.append(memory_type)

                model_id = str(getattr(self.embedder, "model_name", "custom"))
                sem_where.append("e.model = ?")
                sem_params.append(model_id)

                # Calibrated cosine floor: Gemini retrieval embeddings sit higher than small ONNX models
                is_gemini = "gemini" in model_id.lower()
                cos_floor = 0.60 if is_gemini else 0.45

                with self._lock:
                    emb_rows = self._conn.execute(
                        f"""
                        SELECT m.id, m.title, m.memory_type, m.project, m.summary,
                               m.tags_json, m.created_at, m.updated_at, m.valid_from, m.valid_until,
                               m.access_count, e.vector_json
                        FROM memory_embeddings e
                        JOIN memories m ON m.id = e.id
                        WHERE {' AND '.join(sem_where)}
                        """,
                        sem_params,
                    ).fetchall()

                    sem_hits: list[tuple[float, int, SearchResult]] = []
                    for erow in emb_rows:
                        if not self._matches_temporal_row(
                            erow, since_dt=since_dt, until_dt=until_dt, as_of_dt=as_of_dt
                        ):
                            continue
                        row_tags = json.loads(erow["tags_json"])
                        if required_tags:
                            norm_row_tags = {
                                normalize_text(normalize_tag(t))
                                for t in row_tags
                                if normalize_tag(t)
                            }
                            if not required_tags.issubset(norm_row_tags):
                                continue
                        vec = json.loads(erow["vector_json"])
                        cos = cosine_similarity(query_vec, vec)
                        if proj_lower and (erow["project"] or "").lower() == proj_lower:
                            cos *= 1.08
                        if cos >= cos_floor:
                            sem_hits.append(
                                (
                                    cos,
                                    int(erow["access_count"] or 0),
                                    SearchResult(
                                        id=erow["id"],
                                        title=erow["title"],
                                        memory_type=erow["memory_type"],
                                        project=erow["project"],
                                        summary=erow["summary"],
                                        tags=row_tags,
                                        score=round(cos, 4),
                                        updated_at=erow["updated_at"],
                                        related_ids=self._related_ids(self._conn, erow["id"]),
                                    ),
                                )
                            )

                if sem_hits:
                    sem_hits.sort(key=lambda tup: tup[0], reverse=True)
                    fts_order = [r.id for r in scored]
                    sem_order = [sr.id for _, _, sr in sem_hits]

                    # Fair privacy parity: local-only (allow_cloud=False) notes are intentionally
                    # absent from cloud embeddings; preserve their strong FTS ranks in RRF so
                    # privacy protection never penalizes recall ranking.
                    local_only_bonus: list[str] = []
                    if bool(getattr(self.embedder, "is_cloud", False)) and fts_order:
                        with self._lock:
                            ph = ",".join("?" for _ in fts_order)
                            lo_rows = self._conn.execute(
                                f"SELECT id FROM memories WHERE id IN ({ph}) AND allow_cloud = 0",
                                fts_order,
                            ).fetchall()
                        lo_set = {str(r["id"]) for r in lo_rows}
                        local_only_bonus = [fid for fid in fts_order if fid in lo_set]

                    # 3rd signal: 1-hop graph neighbors of top anchors
                    graph_order: list[str] = []
                    anchor_ids = (fts_order[:2] + sem_order[:2])[:4]
                    seen_g: set[str] = set()
                    by_id: dict[str, SearchResult] = {r.id: r for r in scored}
                    for _, _, sr in sem_hits:
                        if sr.id not in by_id:
                            by_id[sr.id] = sr
                    for aid in anchor_ids:
                        if aid in by_id:
                            for nb in by_id[aid].related_ids:
                                if nb in by_id and nb not in seen_g:
                                    seen_g.add(nb)
                                    graph_order.append(nb)

                    # 4th signal: salience / recency ranking among candidates
                    salience_order = [
                        r.id
                        for r in sorted(
                            by_id.values(),
                            key=lambda x: x.updated_at,
                            reverse=True,
                        )
                    ]

                    rrf_lists = [fts_order, sem_order, graph_order, salience_order]
                    rrf_weights = [1.20, 1.25, 0.35, 0.15]
                    if local_only_bonus:
                        rrf_lists.append(local_only_bonus)
                        rrf_weights.append(1.25)

                    rrf_scores = reciprocal_rank_fusion(rrf_lists, weights=rrf_weights)
                    scored = sorted(
                        by_id.values(),
                        key=lambda r: (rrf_scores.get(r.id, 0.0), r.score),
                        reverse=True,
                    )

        if deep:
            return self._deep_rerank_and_expand(
                query,
                scored,
                project=project,
                memory_type=memory_type,
                tags=tags,
                include_superseded=include_superseded,
                since=since,
                until=until,
                as_of=as_of,
                limit=limit,
            )

        return scored[:limit]

    def stats(self) -> dict[str, int]:
        """Return memory counts by status."""
        with self._lock:
            total = self._conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
            active = self._conn.execute("SELECT COUNT(*) FROM memories WHERE status = 'active'").fetchone()[0]
        return {"total": int(total), "active": int(active)}

    def find_duplicate(
        self,
        title: str,
        project: str | None = None,
        memory_type: str | None = None,
    ) -> MemorySummary | None:
        """Return an existing active memory if an exact normalized title match exists in the same scope."""
        self.maybe_sync_vault()
        norm_target = normalize_text(title)
        if not norm_target:
            return None

        clauses = ["status = 'active'", "visibility != 'private'"]
        params: list[object] = []
        if project is None:
            clauses.append("project IS NULL")
        else:
            clauses.append("LOWER(project) = LOWER(?)")
            params.append(project.strip())
        if memory_type:
            clauses.append("memory_type = ?")
            params.append(memory_type)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, title, memory_type, project, status, summary, tags_json, updated_at
                FROM memories
                WHERE {' AND '.join(clauses)}
                """,
                params,
            ).fetchall()

        for row in rows:
            if normalize_text(row["title"]) == norm_target:
                return MemorySummary(
                    id=row["id"],
                    title=row["title"],
                    memory_type=row["memory_type"],
                    project=row["project"],
                    status=row["status"],
                    summary=row["summary"],
                    tags=json.loads(row["tags_json"]),
                    updated_at=row["updated_at"],
                )
        return None

    def hygiene_report(self) -> dict[str, object]:
        """Summarize vault size, status breakdown, and largest Markdown files."""
        self.maybe_sync_vault()
        with self._lock:
            rows = self._conn.execute("SELECT id, status, file_path FROM memories").fetchall()

        by_status: dict[str, int] = {"active": 0, "superseded": 0, "archived": 0}
        sized: list[dict[str, object]] = []
        total_bytes = 0
        for row in rows:
            st_key = str(row["status"])
            by_status[st_key] = by_status.get(st_key, 0) + 1
            fp = Path(row["file_path"])
            try:
                fsize = fp.stat().st_size
            except OSError:
                fsize = 0
            total_bytes += fsize
            sized.append({"id": row["id"], "status": st_key, "bytes": fsize})

        sized.sort(key=lambda item: int(item["bytes"]), reverse=True)
        return {
            "counts": by_status,
            "total_bytes": total_bytes,
            "largest_files": sized[:5],
        }

    def brain_health(self) -> dict[str, Any]:
        """Return comprehensive read-only vault health metrics (excluding private memories)."""
        self.maybe_sync_vault()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, memory_type, project, status, summary, tags_json, file_path,
                       allow_cloud, relations_json, source_refs_json
                FROM memories
                WHERE visibility != 'private'
                ORDER BY id ASC
                """
            ).fetchall()
            # Exclude legitimate `supersedes` history links pointing to `superseded` targets
            broken_rows = self._conn.execute(
                """
                SELECT l.source_id, l.target_id, l.relation_type
                FROM memory_links l
                JOIN memories src ON src.id = l.source_id
                LEFT JOIN memories tgt ON tgt.id = l.target_id
                WHERE src.status = 'active'
                  AND src.visibility != 'private'
                  AND NOT (
                    (l.relation_type = 'supersedes' OR COALESCE(src.supersedes, '') = l.target_id)
                    AND COALESCE(tgt.status, '') = 'superseded'
                  )
                  AND (
                    tgt.id IS NULL
                    OR tgt.status != 'active'
                    OR tgt.visibility = 'private'
                  )
                ORDER BY l.source_id ASC, l.target_id ASC
                LIMIT 20
                """
            ).fetchall()

        counts_by_status: dict[str, int] = {"active": 0, "superseded": 0, "archived": 0}
        counts_by_type: dict[str, int] = {}
        counts_by_project: dict[str, int] = {}
        missing_summary_ids: list[str] = []
        untagged_ids: list[str] = []
        sized: list[dict[str, Any]] = []
        total_bytes = 0
        cloud_blocked_count = 0

        for row in rows:
            st_key = str(row["status"])
            counts_by_status[st_key] = counts_by_status.get(st_key, 0) + 1

            fp = Path(row["file_path"])
            try:
                fsize = fp.stat().st_size
            except OSError:
                fsize = 0
            total_bytes += fsize
            sized.append({"id": row["id"], "status": st_key, "bytes": fsize})

            if st_key == "active":
                mtype = str(row["memory_type"])
                counts_by_type[mtype] = counts_by_type.get(mtype, 0) + 1

                proj_key = str(row["project"]).strip() if row["project"] else "global"
                counts_by_project[proj_key] = counts_by_project.get(proj_key, 0) + 1

                if int(row["allow_cloud"]) == 0:
                    cloud_blocked_count += 1

                if not str(row["summary"] or "").strip():
                    missing_summary_ids.append(row["id"])

                tags_list = json.loads(row["tags_json"])
                if not tags_list:
                    untagged_ids.append(row["id"])

        sized.sort(key=lambda item: int(item["bytes"]), reverse=True)
        broken_links = [
            {"source_id": str(r["source_id"]), "target_id": str(r["target_id"])}
            for r in broken_rows
        ]

        with self._lock:
            linked_rows = self._conn.execute(
                """
                SELECT l.source_id, l.target_id
                FROM memory_links l
                JOIN memories src ON src.id = l.source_id
                JOIN memories tgt ON tgt.id = l.target_id
                WHERE src.status = 'active' AND tgt.status = 'active'
                """
            ).fetchall()
            active_rows = self._conn.execute(
                """
                SELECT id, title, memory_type, project, keywords_json
                FROM memories
                WHERE status = 'active' AND visibility != 'private'
                ORDER BY updated_at DESC
                """
            ).fetchall()

        linked_ids = {str(r["source_id"]) for r in linked_rows} | {
            str(r["target_id"]) for r in linked_rows
        }
        orphan_ids = [
            str(r["id"])
            for r in active_rows
            if str(r["memory_type"]) != "preference" and str(r["id"]) not in linked_ids
        ]

        tokenized_items: list[tuple[str, str | None, set[str]]] = []
        for r in active_rows:
            kws = " ".join(json.loads(r["keywords_json"]))
            toks = extract_words(normalize_text(f"{r['title']} {kws}"))
            if toks:
                tokenized_items.append((str(r["id"]), (r["project"] or "").lower() or None, toks))

        potential_duplicates: list[dict[str, object]] = []
        for i in range(len(tokenized_items)):
            id_a, proj_a, toks_a = tokenized_items[i]
            for j in range(i + 1, len(tokenized_items)):
                id_b, proj_b, toks_b = tokenized_items[j]
                if proj_a != proj_b:
                    continue
                union = toks_a | toks_b
                if not union:
                    continue
                sim = len(toks_a & toks_b) / len(union)
                if sim >= 0.55:
                    potential_duplicates.append(
                        {"a": id_a, "b": id_b, "similarity": round(sim, 2)}
                    )
        potential_duplicates.sort(key=lambda item: float(item["similarity"]), reverse=True)

        return {
            "counts_by_status": counts_by_status,
            "counts_by_type": counts_by_type,
            "counts_by_project": counts_by_project,
            "cloud_protected_count": cloud_blocked_count,
            "missing_summary_ids": missing_summary_ids,
            "untagged_ids": untagged_ids,
            "broken_links": broken_links,
            "orphan_ids": orphan_ids,
            "potential_duplicates": potential_duplicates[:10],
            "total_bytes": total_bytes,
            "largest_files": sized[:5],
        }

    def prune_inactive(self, older_than_days: int = 90, dry_run: bool = True) -> dict[str, object]:
        """Move archived/superseded notes older than N days into vault/.archive/ (never touches active)."""
        self.maybe_sync_vault()
        cutoff = datetime.now(timezone.utc) - timedelta(days=max(0, older_than_days))

        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, status, updated_at, file_path
                FROM memories
                WHERE status IN ('archived', 'superseded')
                """
            ).fetchall()

        candidates: list[dict[str, str]] = []
        for row in rows:
            dt = _parse_iso(row["updated_at"])
            if dt is not None and dt <= cutoff:
                candidates.append(
                    {
                        "id": row["id"],
                        "status": row["status"],
                        "updated_at": row["updated_at"],
                        "file_path": row["file_path"],
                    }
                )

        moved: list[str] = []
        if not dry_run and candidates:
            archive_dir = self.vault.vault_dir / ".archive"
            archive_dir.mkdir(parents=True, exist_ok=True)
            for item in candidates:
                src = Path(item["file_path"])
                if src.exists():
                    dest = archive_dir / src.name
                    shutil.move(str(src), str(dest))
                    moved.append(item["id"])
            self.sync_vault()

        return {
            "dry_run": dry_run,
            "older_than_days": older_than_days,
            "matched": len(candidates),
            "moved": len(moved),
            "ids": [c["id"] for c in candidates],
        }

    def get_graph(
        self,
        project: str | None = None,
        include_inactive: bool = False,
        limit: int = 250,
    ) -> dict[str, Any]:
        """Return nodes, edges, and summary counts for the Second Brain Explorer UI."""
        self.maybe_sync_vault()
        capped_limit = max(1, min(limit, 500))

        where_clauses = ["visibility != 'private'"]
        params: list[object] = []
        if not include_inactive:
            where_clauses.append("status = 'active'")
        if project:
            where_clauses.append("(LOWER(project) = LOWER(?) OR project IS NULL)")
            params.append(project.strip())

        where_sql = " AND ".join(where_clauses)
        params.append(capped_limit)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, title, memory_type, project, status, summary,
                       tags_json, updated_at, supersedes, allow_cloud, access_count
                FROM memories
                WHERE {where_sql}
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()

            node_ids = {row["id"] for row in rows}
            edges: list[dict[str, str]] = []
            seen_edges: set[tuple[str, str, str]] = set()
            degree_map: dict[str, int] = {}

            def _add_edge(src: str, dst: str, kind: str, relation_type: str = "link") -> None:
                if src == dst or src not in node_ids or dst not in node_ids:
                    return
                key = (src, dst, kind)
                if key in seen_edges:
                    return
                seen_edges.add(key)
                edges.append(
                    {
                        "source": src,
                        "target": dst,
                        "kind": kind,
                        "relation_type": relation_type,
                    }
                )
                degree_map[src] = degree_map.get(src, 0) + 1
                degree_map[dst] = degree_map.get(dst, 0) + 1

            if node_ids:
                link_rows = self._conn.execute(
                    "SELECT source_id, target_id, relation_type FROM memory_links"
                ).fetchall()
                for lr in link_rows:
                    _add_edge(
                        lr["source_id"],
                        lr["target_id"],
                        "link",
                        str(lr["relation_type"] or "link"),
                    )

            for row in rows:
                sup = row["supersedes"]
                if sup:
                    _add_edge(row["id"], sup, "supersedes", "supersedes")

        nodes: list[dict[str, Any]] = []
        by_type: dict[str, int] = {}
        projects: set[str] = set()
        for row in rows:
            mtype = row["memory_type"]
            by_type[mtype] = by_type.get(mtype, 0) + 1
            if row["project"]:
                projects.add(row["project"])
            nodes.append(
                {
                    "id": row["id"],
                    "title": row["title"],
                    "memory_type": mtype,
                    "project": row["project"],
                    "status": row["status"],
                    "summary": row["summary"],
                    "tags": json.loads(row["tags_json"]),
                    "updated_at": row["updated_at"],
                    "supersedes": row["supersedes"],
                    "allow_cloud": bool(row["allow_cloud"]),
                    "access_count": int(row["access_count"] or 0),
                    "degree": degree_map.get(row["id"], 0),
                }
            )

        return {
            "nodes": nodes,
            "edges": edges,
            "projects": sorted(projects),
            "counts": {
                "nodes": len(nodes),
                "edges": len(edges),
                "by_type": by_type,
            },
        }
