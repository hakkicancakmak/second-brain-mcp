import json
from pathlib import Path

from second_brain.index import MemoryIndex
from second_brain.transfer import export_memories, import_memories
from second_brain.vault import MarkdownVault


def _make_index(tmp_path: Path, name: str = "a") -> MemoryIndex:
    vault = MarkdownVault(tmp_path / f"vault_{name}")
    return MemoryIndex(vault=vault, db_path=tmp_path / f"data_{name}" / "brain.db", min_score=0.10)


def test_export_and_import_jsonl_roundtrip_and_secret_rejection(tmp_path: Path):
    src = _make_index(tmp_path, "src")
    src.remember(
        title="Redis Queue Choice",
        content="Use Redis Streams for background jobs.",
        memory_type="decision",
        project="api",
        tags=["redis", "queue"],
        keywords=["redis", "streams", "queue"],
        source_refs=["src/worker/queue.py"],
    )
    src.remember(
        title="Private Diary",
        content="Never export this.",
        memory_type="note",
        visibility="private",
    )

    export_file = tmp_path / "export.jsonl"
    exp = export_memories(src, output_path=export_file, fmt="jsonl")
    assert exp["count"] == 1
    exported_text = export_file.read_text(encoding="utf-8")
    assert "Private Diary" not in exported_text
    assert "file_path" not in exported_text

    # Append a secret-bearing line to verify import skips secrets safely
    secret_line = json.dumps(
        {
            "title": "Leaked Key",
            "content": "ghp_1234567890abcdefghijklmnopqrstuvwxyzABCD",
            "memory_type": "note",
        }
    )
    export_file.write_text(exported_text + secret_line + "\n", encoding="utf-8")

    dst = _make_index(tmp_path, "dst")
    res = import_memories(dst, export_file)
    assert res["imported"] == 1
    assert res["skipped_secrets"] == 1
    hits = dst.recall("src/worker/queue.py", project="api")
    assert len(hits) == 1
    assert hits[0].title == "Redis Queue Choice"

    # Re-importing skips duplicates
    res2 = import_memories(dst, export_file)
    assert res2["imported"] == 0
    assert res2["skipped_duplicates"] == 1


def test_import_official_server_memory_jsonl(tmp_path: Path):
    idx = _make_index(tmp_path, "srvmem")
    ref_file = tmp_path / "memory.jsonl"
    ref_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "type": "entity",
                        "name": "AuthService",
                        "entityType": "service",
                        "observations": ["Issues 15-minute JWTs", "Rotates refresh tokens"],
                    }
                ),
                json.dumps(
                    {
                        "type": "entity",
                        "name": "RedisCluster",
                        "entityType": "database",
                        "observations": ["Stores revoked JTI blocklist"],
                    }
                ),
                json.dumps(
                    {
                        "type": "relation",
                        "from": "AuthService",
                        "to": "RedisCluster",
                        "relationType": "depends_on",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    res = import_memories(idx, ref_file, default_project="core")
    assert res["format"] == "server-memory"
    assert res["imported"] == 2
    assert res["relations_linked"] == 1

    graph = idx.get_graph(project="core")
    assert graph["counts"]["nodes"] == 2
    assert any(e["relation_type"] == "depends_on" for e in graph["edges"])


def test_import_markdown_directory(tmp_path: Path):
    md_dir = tmp_path / "external_notes"
    md_dir.mkdir()
    (md_dir / "postgres-tuning.md").write_text(
        "---\ntitle: Postgres Connection Pooling\ntype: pattern\ntags: [postgres, pool]\n---\n\nUse PgBouncer in transaction mode.\n",
        encoding="utf-8",
    )

    idx = _make_index(tmp_path, "md")
    res = import_memories(idx, md_dir, default_project="db")
    assert res["format"] == "markdown"
    assert res["imported"] == 1
    assert idx.recall("PgBouncer", project="db")[0].title == "Postgres Connection Pooling"
