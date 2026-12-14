import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path

from httpx import ASGITransport, AsyncClient
import pytest

from second_brain.config import Settings
from second_brain.index import MemoryIndex
from second_brain.server import create_asgi_app
from second_brain.vault import MarkdownVault


class _KeywordFreeMockEmbedder:
    """Deterministic embedder mapping semantic concepts to orthogonal axes without lexical overlap."""

    model_name = "mock-semantic-v1"

    def embed_text(self, text: str) -> list[float]:
        low = text.lower()
        # Concept 1: database latency / connection pool / slow query
        c_db = 1.0 if any(w in low for w in ("postgres", "pgbouncer", "latency", "slow", "database", "sql")) else 0.0
        # Concept 2: authentication / token / login
        c_auth = 1.0 if any(w in low for w in ("jwt", "oauth", "login", "authentication", "session")) else 0.0
        return [c_db, c_auth, 0.05]


def test_restore_memory_typed_relations_provenance_and_health(tmp_path: Path):
    vault = MarkdownVault(tmp_path / "vault")
    idx = MemoryIndex(vault=vault, db_path=tmp_path / "data" / "brain.db", min_score=0.10)

    root = idx.remember(
        title="JWT Session Policy",
        content="Use 15-minute access tokens.",
        memory_type="decision",
        project="auth",
        tags=["jwt", "auth"],
        keywords=["jwt", "auth", "token", "session"],
        source_refs=["src/auth/jwt.py", "PR#104"],
    )
    fix = idx.remember(
        title="Fix Refresh Token Race",
        content=f"Lock refresh rotation per family. Root decision: [[{root.id}|fixes]].",
        memory_type="bugfix",
        project="auth",
        tags=["jwt", "race"],
        keywords=["refresh", "token", "race", "lock"],
        relations=[{"target": root.id, "type": "fixes"}],
        source_refs=["src/auth/refresh.py"],
    )
    orphan = idx.remember(
        title="JWT Session Policy Duplicate Draft",
        content="Draft note on JWT session policy and token auth.",
        memory_type="note",
        project="auth",
        keywords=["jwt", "auth", "token", "session"],
    )

    # Provenance searchable via recall
    prov_hits = idx.recall("src/auth/jwt.py", project="auth")
    assert prov_hits[0].id == root.id

    # Typed relations persisted in Markdown, read_memory, and get_graph()
    reloaded_fix = idx.read_memory(fix.id)
    assert reloaded_fix is not None
    assert {"target": root.id, "type": "fixes"} in reloaded_fix.relations
    assert "src/auth/refresh.py" in reloaded_fix.source_refs

    graph = idx.get_graph(project="auth")
    assert any(
        e["source"] == fix.id and e["target"] == root.id and e["relation_type"] == "fixes"
        for e in graph["edges"]
    )

    # brain_health detects orphan and potential near-duplicate
    health = idx.brain_health()
    assert orphan.id in health["orphan_ids"]
    assert any(
        {pair["a"], pair["b"]} == {root.id, orphan.id}
        for pair in health["potential_duplicates"]
    )

    # forget_memory -> hidden from recall -> restore_memory -> visible again
    idx.forget_memory(root.id, reason="Temporary archive")
    assert all(h.id != root.id for h in idx.recall("JWT Session Policy", project="auth"))

    restored, already_active = idx.restore_memory(root.id)
    assert restored.status == "active"
    assert already_active is False
    assert any(h.id == root.id for h in idx.recall("JWT Session Policy", project="auth"))

    _, already_active_2 = idx.restore_memory(root.id)
    assert already_active_2 is True


def test_optional_semantic_hybrid_recall_with_vector_caching(tmp_path: Path):
    vault = MarkdownVault(tmp_path / "vault")
    idx = MemoryIndex(
        vault=vault,
        db_path=tmp_path / "data" / "brain.db",
        min_score=0.10,
        embedder=_KeywordFreeMockEmbedder(),
    )
    db_note = idx.remember(
        title="Enable PgBouncer Transaction Pooling",
        content="Reduces Postgres handshake overhead under bursty traffic.",
        memory_type="pattern",
        project="core",
        keywords=["pgbouncer", "postgres", "pooling"],
    )

    # Verify vector was cached in memory_embeddings
    row = idx._conn.execute("SELECT model, content_hash FROM memory_embeddings WHERE id = ?", (db_note.id,)).fetchone()
    assert row is not None and row["model"] == "mock-semantic-v1"

    # Query with ZERO lexical overlap ("slow database latency") -> found via semantic RRF!
    hits = idx.recall("slow database latency", project="core")
    assert len(hits) == 1
    assert hits[0].id == db_note.id


def test_full_stdio_mcp_protocol_e2e(tmp_path: Path):
    skills_dir = tmp_path / "skills"
    (skills_dir / "memory-workflow").mkdir(parents=True)
    (skills_dir / "memory-workflow" / "SKILL.md").write_text(
        "---\nname: memory-workflow\ndescription: Workflow\n---\n\n# Workflow\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["BRAIN_VAULT_DIR"] = str(tmp_path / "vault")
    env["BRAIN_DB_PATH"] = str(tmp_path / "data" / "brain.db")
    env["BRAIN_SKILLS_DIR"] = str(skills_dir)

    proc = subprocess.Popen(
        [sys.executable, "-m", "second_brain.cli", "serve", "--stdio"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        q: queue.Queue[str | None] = queue.Queue()

        def _reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                q.put(line)
            q.put(None)

        threading.Thread(target=_reader, daemon=True).start()

        def _send(obj: dict) -> None:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()

        def _recv(target_id: int) -> dict:
            while True:
                line = q.get(timeout=15)
                assert line is not None, "Server exited prematurely"
                s = line.strip()
                if not s:
                    continue
                msg = json.loads(s)
                if msg.get("id") == target_id:
                    return msg

        _send(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {"extensions": {"io.modelcontextprotocol/skills": {}}},
                    "clientInfo": {"name": "e2e-client", "version": "1.0"},
                },
            }
        )
        init_res = _recv(1)
        assert init_res["result"]["serverInfo"]["version"] == "0.3.0"
        _send({"jsonrpc": "2.0", "method": "notifications/initialized"})

        # 1. Verify tools/list wire schema includes annotations & parameter descriptions
        _send({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tools = _recv(2)["result"]["tools"]
        by_name = {t["name"]: t for t in tools}
        assert "restore_memory" in by_name
        assert by_name["recall"]["annotations"]["readOnlyHint"] is True
        assert by_name["remember"]["annotations"]["readOnlyHint"] is False
        assert "description" in by_name["remember"]["inputSchema"]["properties"]["relations"]
        assert "description" in by_name["remember"]["inputSchema"]["properties"]["source_refs"]

        # 2. Remember -> Read -> Forget -> Restore -> Health -> UI
        _send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "remember",
                    "arguments": {
                        "title": "E2E Wire Decision",
                        "content": "Verify full stdio lifecycle over MCP.",
                        "memory_type": "decision",
                        "project": "e2e",
                        "source_refs": ["tests/test_v03_e2e.py"],
                        "keywords": ["e2e", "stdio", "mcp", "lifecycle"],
                    },
                },
            }
        )
        rem_payload = json.loads(_recv(3)["result"]["content"][0]["text"])
        assert rem_payload["saved"] is True
        mem_id = rem_payload["id"]

        _send(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {"name": "forget_memory", "arguments": {"memory_id": mem_id, "reason": "test"}},
            }
        )
        assert json.loads(_recv(4)["result"]["content"][0]["text"])["archived"] is True

        _send(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {"name": "restore_memory", "arguments": {"memory_id": mem_id}},
            }
        )
        rest_payload = json.loads(_recv(5)["result"]["content"][0]["text"])
        assert rest_payload["restored"] is True
        assert rest_payload["status"] == "active"

        _send(
            {
                "jsonrpc": "2.0",
                "id": 6,
                "method": "tools/call",
                "params": {"name": "open_brain_ui", "arguments": {"project": "e2e"}},
            }
        )
        ui_res = _recv(6)["result"]
        assert ui_res["structuredContent"]["graph"]["counts"]["nodes"] == 1

        # 3. SEP-2640 skills/list & MCP UI resource read
        _send({"jsonrpc": "2.0", "id": 7, "method": "skills/list", "params": {}})
        assert len(_recv(7)["result"]["skills"]) == 1

        _send(
            {
                "jsonrpc": "2.0",
                "id": 8,
                "method": "resources/read",
                "params": {"uri": "ui://second-brain/explorer.html"},
            }
        )
        ui_html = _recv(8)["result"]["contents"][0]["text"]
        assert "Second Brain Explorer" in ui_html

        proc.stdin.close()
        proc.wait(timeout=5)
    finally:
        if proc.poll() is None:
            proc.kill()


@pytest.mark.anyio
async def test_streamable_http_v03_restore_and_health_e2e(tmp_path: Path):
    skills_dir = tmp_path / "skills"
    (skills_dir / "memory-workflow").mkdir(parents=True)
    (skills_dir / "memory-workflow" / "SKILL.md").write_text(
        "---\nname: memory-workflow\ndescription: Workflow\n---\n\n# Workflow\n",
        encoding="utf-8",
    )
    settings = Settings(
        vault_dir=tmp_path / "vault",
        db_path=tmp_path / "data" / "brain.db",
        skills_dir=skills_dir,
        auth_token="e2e-http-token",
    )
    app, mcp, _ = create_asgi_app(settings)
    transport = ASGITransport(app=app)
    headers = {
        "Authorization": "Bearer e2e-http-token",
        "Accept": "application/json, text/event-stream",
        "Content-Type": "application/json",
    }

    async with mcp.session_manager.run():
        async with AsyncClient(transport=transport, base_url="http://127.0.0.1:8765") as client:
            init = await client.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "http-e2e", "version": "1.0"},
                    },
                },
            )
            assert init.status_code == 200
            sid = init.headers["mcp-session-id"]
            h2 = {**headers, "mcp-session-id": sid}
            await client.post("/mcp", headers=h2, json={"jsonrpc": "2.0", "method": "notifications/initialized"})

            health_res = await client.get("/health")
            assert health_res.status_code == 200
            assert health_res.json()["status"] == "ok"

            call_health = await client.post(
                "/mcp",
                headers=h2,
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "brain_health", "arguments": {}},
                },
            )
            assert call_health.status_code == 200
