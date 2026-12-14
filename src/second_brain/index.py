"""SQLite FTS5 + 1-hop graph index derived from the Markdown vault."""

from __future__ import annotations

import json
import math
import os
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from .embeddings import cosine_similarity, reciprocal_rank_fusion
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
from .vault import MarkdownVault, normalize_relations, normalize_source_refs


def _parse_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


class MemoryIndex:
    """Derived SQLite FTS5 + link graph index over a MarkdownVault."""

    def __init__(
        self,
        vault: MarkdownVault,
        db_path: Path,
        min_score: float = 0.15,
        embedder: Embedder | None = None,
        sync_cooldown_sec: float = 0.0,
    ) -> None:
        self.vault = vault
        self.db_path = db_path
        self.min_score = min_score
        self.embedder = embedder or NullEmbedder()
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

    def close(self) -> None:
        """Close the persistent SQLite connection."""
        with self._lock:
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
                    content_hash TEXT NOT NULL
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
            if "relations_json" not in mem_cols:
                self._conn.execute(
                    "ALTER TABLE memories ADD COLUMN relations_json TEXT NOT NULL DEFAULT '[]'"
                )
            if "source_refs_json" not in mem_cols:
                self._conn.execute(
                    "ALTER TABLE memories ADD COLUMN source_refs_json TEXT NOT NULL DEFAULT '[]'"
                )
            link_cols = {
                row["name"] for row in self._conn.execute("PRAGMA table_info(memory_links)").fetchall()
            }
            if "relation_type" not in link_cols:
                self._conn.execute(
                    "ALTER TABLE memory_links ADD COLUMN relation_type TEXT NOT NULL DEFAULT 'link'"
                )

    def sync_vault(self) -> dict[str, int]:
        """Incrementally synchronize the SQLite index with the Markdown vault."""
        records = self.vault.scan_all()
        by_id = {rec.id: rec for rec in records}

        added = 0
        updated = 0
        removed = 0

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
                    self._upsert_in_tx(self._conn, rec)
                    added += 1
                elif existing[mem_id] != rec.content_hash:
                    self._upsert_in_tx(self._conn, rec)
                    updated += 1

        self._last_vault_sig = self._vault_signature()
        self._last_sync_check = time.monotonic()
        return {"added": added, "updated": updated, "removed": removed, "total": len(by_id)}

    def _delete_in_tx(self, conn: sqlite3.Connection, mem_id: str) -> None:
        conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
        conn.execute("DELETE FROM memories_fts WHERE id = ?", (mem_id,))
        conn.execute("DELETE FROM memory_links WHERE source_id = ? OR target_id = ?", (mem_id, mem_id))
        conn.execute("DELETE FROM memory_embeddings WHERE id = ?", (mem_id,))

    def _upsert_in_tx(self, conn: sqlite3.Connection, rec: MemoryRecord) -> None:
        conn.execute(
            """
            INSERT INTO memories (
                id, title, memory_type, project, status, supersedes, visibility,
                summary, tags_json, keywords_json, links_json, relations_json, source_refs_json,
                body, created_at, updated_at, file_path, content_hash
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                title=excluded.title,
                memory_type=excluded.memory_type,
                project=excluded.project,
                status=excluded.status,
                supersedes=excluded.supersedes,
                visibility=excluded.visibility,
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

        conn.execute("DELETE FROM memory_links WHERE source_id = ?", (rec.id,))
        for target in rec.links:
            rtype = rel_type_by_target.get(target, "link")
            conn.execute(
                "INSERT OR IGNORE INTO memory_links (source_id, target_id, relation_type) VALUES (?, ?, ?)",
                (rec.id, target, rtype),
            )

        if not isinstance(self.embedder, NullEmbedder) and rec.visibility != "private":
            existing_emb = conn.execute(
                "SELECT content_hash FROM memory_embeddings WHERE id = ?", (rec.id,)
            ).fetchone()
            if existing_emb is None or existing_emb["content_hash"] != rec.content_hash:
                emb_text = "\n".join(
                    part
                    for part in [
                        rec.title,
                        rec.summary,
                        " ".join(rec.tags),
                        " ".join(rec.keywords),
                        rec.body,
                    ]
                    if part
                )
                vec = self.embedder.embed_text(emb_text)
                if vec:
                    model_id = str(getattr(self.embedder, "model_name", "custom"))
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
        supersedes: str | None = None,
    ) -> MemoryRecord:
        """Create and index a new memory in the Markdown vault."""
        mem_id = self.vault.generate_id(memory_type, title)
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

    def read_memory(self, memory_id: str) -> MemoryRecord | None:
        """Load a full memory record by ID."""
        self.maybe_sync_vault()
        with self._lock:
            row = self._conn.execute("SELECT file_path FROM memories WHERE id = ?", (memory_id,)).fetchone()
        if not row:
            return None
        path = Path(row["file_path"])
        if not path.exists():
            return None
        return self.vault.read_file(path)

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
    ) -> MemoryRecord:
        """Update an existing non-archived memory in-place in Markdown and SQLite."""
        if memory_type is not None and memory_type not in VALID_MEMORY_TYPES:
            raise ValueError(
                f"Invalid memory_type '{memory_type}'. Valid: {', '.join(VALID_MEMORY_TYPES)}"
            )
        rec = self.read_memory(memory_id)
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
        """Replace an outdated memory with a new one and mark the old one superseded."""
        old_rec = self.read_memory(old_id)
        if old_rec is None:
            raise ValueError(f"Memory not found: {old_id}")

        old_rec.status = "superseded"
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
            visibility=old_rec.visibility,
            supersedes=old_id,
        )

        with self._lock, self._conn:
            self._upsert_in_tx(self._conn, updated_old)
            self._upsert_in_tx(self._conn, new_rec)
        self._last_vault_sig = self._vault_signature()
        self._last_sync_check = time.monotonic()
        return new_rec

    def forget_memory(self, memory_id: str, reason: str = "") -> MemoryRecord:
        """Archive a memory safely in Markdown and index (non-destructive)."""
        rec = self.read_memory(memory_id)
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
        rec = self.read_memory(memory_id)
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

    def list_memories(
        self,
        project: str | None = None,
        memory_type: str | None = None,
        include_superseded: bool = False,
        limit: int = 20,
    ) -> list[MemorySummary]:
        """List recent non-private memories with optional project and type filters."""
        self.maybe_sync_vault()
        clauses = ["visibility != 'private'", "status != 'archived'"]
        params: list[object] = []
        if not include_superseded:
            clauses.append("status = 'active'")
        if project:
            clauses.append("project = ?")
            params.append(project)
        if memory_type:
            clauses.append("memory_type = ?")
            params.append(memory_type)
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

    def get_project_context(self, project: str, limit: int = 12) -> list[MemorySummary]:
        """Return concise active context for a project plus global preferences."""
        self.maybe_sync_vault()
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, title, memory_type, project, status, summary, tags_json, updated_at
                FROM memories
                WHERE status = 'active'
                  AND visibility != 'private'
                  AND (
                    project = :project
                    OR (project IS NULL AND memory_type = 'preference')
                  )
                ORDER BY
                  CASE
                    WHEN project = :project AND memory_type = 'project' THEN 0
                    WHEN project = :project AND memory_type = 'decision' THEN 1
                    WHEN project = :project AND memory_type = 'pattern' THEN 2
                    WHEN project IS NULL AND memory_type = 'preference' THEN 3
                    WHEN project = :project AND memory_type = 'preference' THEN 4
                    WHEN project = :project AND memory_type IN ('bugfix', 'note') THEN 5
                    ELSE 6
                  END,
                  updated_at DESC
                LIMIT :limit
                """,
                {"project": project, "limit": limit},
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

    def recall(
        self,
        query: str,
        project: str | None = None,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        include_superseded: bool = False,
        limit: int = 5,
    ) -> list[SearchResult]:
        """Weighted BM25 + multilingual Unicode normalization + project scoping + 1-hop graph recall."""
        self.maybe_sync_vault()
        fts_expr, tokens = build_fts_query(query)
        if not fts_expr:
            return []

        where_clauses = ["m.visibility != 'private'", "m.status != 'archived'"]
        params: list[object] = [fts_expr]

        if not include_superseded:
            where_clauses.append("m.status = 'active'")
        if project:
            where_clauses.append("(m.project = ? OR m.project IS NULL)")
            params.append(project)
        if memory_type:
            where_clauses.append("m.memory_type = ?")
            params.append(memory_type)

        where_sql = " AND ".join(where_clauses)

        # FTS5 bm25() returns negative scores (more negative = better match)
        sql = f"""
            SELECT
                m.id, m.title, m.memory_type, m.project, m.summary,
                m.tags_json, m.updated_at,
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
        params.append(max(limit * 5, 25))

        now = datetime.now(timezone.utc)
        required_tags = {
            normalize_text(normalize_tag(t))
            for t in (tags or [])
            if normalize_tag(t)
        }
        scored: list[SearchResult] = []

        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            for row in rows:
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

                # Combine BM25 (when corpus is large enough for positive IDF)
                # with field-weighted lexical coverage (accurate even on 1-5 note vaults).
                bm25_norm = bm25_pos / (bm25_pos + 5.0)
                score = (0.45 * bm25_norm + 0.55 * field_hits) * (0.4 + 0.6 * coverage)

                if project and row["project"] == project:
                    score *= 1.35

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

        # Optional hybrid semantic RRF fusion when an Embedder is configured.
        if not isinstance(self.embedder, NullEmbedder):
            query_vec = self.embedder.embed_text(query)
            if query_vec:
                sem_where = ["m.visibility != 'private'", "m.status != 'archived'"]
                sem_params: list[object] = []
                if not include_superseded:
                    sem_where.append("m.status = 'active'")
                if project:
                    sem_where.append("(m.project = ? OR m.project IS NULL)")
                    sem_params.append(project)
                if memory_type:
                    sem_where.append("m.memory_type = ?")
                    sem_params.append(memory_type)

                with self._lock:
                    emb_rows = self._conn.execute(
                        f"""
                        SELECT m.id, m.title, m.memory_type, m.project, m.summary,
                               m.tags_json, m.updated_at, e.vector_json
                        FROM memory_embeddings e
                        JOIN memories m ON m.id = e.id
                        WHERE {' AND '.join(sem_where)}
                        """,
                        sem_params,
                    ).fetchall()

                    sem_hits: list[tuple[float, SearchResult]] = []
                    for erow in emb_rows:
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
                        if project and erow["project"] == project:
                            cos *= 1.1
                        if cos >= 0.45:
                            sem_hits.append(
                                (
                                    cos,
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
                    sem_hits.sort(key=lambda pair: pair[0], reverse=True)
                    fts_order = [r.id for r in scored]
                    sem_order = [sr.id for _, sr in sem_hits]
                    rrf_scores = reciprocal_rank_fusion([fts_order, sem_order])
                    by_id: dict[str, SearchResult] = {r.id: r for r in scored}
                    for _, sr in sem_hits:
                        if sr.id not in by_id:
                            by_id[sr.id] = sr
                    fused = sorted(
                        by_id.values(),
                        key=lambda r: (rrf_scores.get(r.id, 0.0), r.score),
                        reverse=True,
                    )
                    return fused[:limit]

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
            clauses.append("project = ?")
            params.append(project)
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
            rows = self._conn.execute(
                "SELECT id, status, file_path FROM memories"
            ).fetchall()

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
                SELECT id, memory_type, project, status, summary, tags_json, file_path
                FROM memories
                WHERE visibility != 'private'
                ORDER BY id ASC
                """
            ).fetchall()
            broken_rows = self._conn.execute(
                """
                SELECT l.source_id, l.target_id
                FROM memory_links l
                JOIN memories src ON src.id = l.source_id
                LEFT JOIN memories tgt ON tgt.id = l.target_id
                WHERE src.status = 'active'
                  AND src.visibility != 'private'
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
                "SELECT source_id, target_id FROM memory_links"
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

        # Detect potential near-duplicate pairs within same project scope via token Jaccard
        tokenized_items: list[tuple[str, str | None, set[str]]] = []
        for r in active_rows:
            kws = " ".join(json.loads(r["keywords_json"]))
            toks = extract_words(normalize_text(f"{r['title']} {kws}"))
            if toks:
                tokenized_items.append((str(r["id"]), r["project"], toks))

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
            where_clauses.append("(project = ? OR project IS NULL)")
            params.append(project)

        where_sql = " AND ".join(where_clauses)
        params.append(capped_limit)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT id, title, memory_type, project, status, summary,
                       tags_json, updated_at, supersedes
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
