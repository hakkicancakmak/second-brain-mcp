"""Comprehensive tests for v0.4.0 / Phase 1, Phase 2, and Phase 3 features."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from second_brain.cli import main as cli_main
from second_brain.config import Settings
from second_brain.connector import connect_ides
from second_brain.index import MemoryIndex
from second_brain.ingest import harvest_git_memories, ingest_source
from second_brain.server import create_asgi_app, create_mcp_server
from second_brain.sleep_engine import approve_proposal, list_proposals, reject_proposal, run_sleep_consolidation
from second_brain.transfer import export_memories
from second_brain.vault import MarkdownVault


class _MockCloudEmbedder:
    model_name = "mock-cloud-embed"
    is_cloud = True

    def __init__(self) -> None:
        self.seen_texts: list[str] = []

    def embed_text(self, text: str) -> list[float]:
        self.seen_texts.append(text)
        t = text.lower()
        return [
            1.0 if ("homelab" in t or "firewall" in t) else 0.0,
            1.0 if ("blog" in t or "prose" in t or "writing" in t) else 0.0,
            1.0 if ("redis" in t or "queue" in t) else 0.0,
            0.1,
        ]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_text(text)


class _MockCloudLLM:
    provider = "mock-gemini"
    is_cloud = True
    last_usage = {"prompt_tokens": 120, "output_tokens": 80, "total_tokens": 200}

    def __init__(self, responses: list[Any] | None = None) -> None:
        self.prompts: list[str] = []
        self._responses = list(responses or [])

    def available(self) -> bool:
        return True

    def generate_text(self, prompt: str, **kwargs: Any) -> str:
        self.prompts.append(prompt)
        return "ok"

    def generate_json(self, prompt: str, **kwargs: Any) -> Any:
        self.prompts.append(prompt)
        if self._responses:
            return self._responses.pop(0)
        return {}

    def generate_multimodal_json(self, prompt: str, parts: list[dict[str, Any]], **kwargs: Any) -> Any:
        self.prompts.append(prompt)
        if self._responses:
            return self._responses.pop(0)
        return {}


def _make_idx(tmp_path: Path, **kwargs: Any) -> MemoryIndex:
    return MemoryIndex(vault=MarkdownVault(tmp_path / "vault"), db_path=tmp_path / "brain.db", **kwargs)


def test_case_insensitive_project_and_temporal_queries(tmp_path: Path):
    idx = _make_idx(tmp_path)
    old_dec = idx.remember(
        title="Use SQLite Queue",
        content="Initial queue architecture using SQLite.",
        memory_type="decision",
        project="Ep",
        tags=["queue"],
        keywords=["sqlite", "queue"],
        valid_from="2026-01-01T00:00:00Z",
    )
    new_dec = idx.supersede_memory(
        old_id=old_dec.id,
        title="Use Redis Streams",
        content="Switched to Redis Streams for async jobs.",
        tags=["queue"],
        keywords=["redis", "streams", "queue"],
    )
    expired = idx.remember(
        title="Temporary debug flag",
        content="Debug flag for temporary session.",
        memory_type="note",
        project="ep",
        tags=["debug"],
        keywords=["debug", "temporary"],
        expires_at="2020-01-01T00:00:00Z",
    )

    # Case-insensitive project matching
    ctx = idx.get_project_context("ep")
    assert any(m.id == new_dec.id for m in ctx)
    assert all(m.id != expired.id for m in ctx)
    assert len(idx.list_memories(project="EP")) == 1

    # Bi-temporal as_of lookup recovers old decision valid in mid-2026
    hist = idx.recall(query="SQLite queue", project="ep", as_of="2026-06-01T00:00:00Z")
    assert any(h.id == old_dec.id for h in hist)

    # Valid supersedes link must NOT show up as broken_link
    health = idx.brain_health()
    assert health["broken_links"] == []
    idx.close()


def test_cloud_privacy_isolation_enforced_across_embedder_llm_and_notebooklm(tmp_path: Path):
    emb = _MockCloudEmbedder()
    llm = _MockCloudLLM(
        responses=[
            {"links": [], "merges": [], "contradictions": [], "syntheses": []},
        ]
    )
    idx = _make_idx(tmp_path, embedder=emb, llm=llm)

    pub = idx.remember(
        title="Public Blog Writing Guide",
        content="Keep technical blog prose direct and crisp.",
        memory_type="pattern",
        project="my-blog",
        tags=["writing"],
        keywords=["blog", "writing", "prose"],
        allow_cloud=True,
    )
    local_only = idx.remember(
        title="Home Server LAN IPs",
        content="Internal homelab firewall and LAN IP 192.168.99.9.",
        memory_type="note",
        project=None,
        tags=["homelab"],
        keywords=["homelab", "firewall"],
        allow_cloud=False,
    )
    priv = idx.remember(
        title="Private Diary",
        content="Strictly private thoughts.",
        memory_type="note",
        visibility="private",
    )

    # Cloud embedder must ONLY see pub, NEVER local_only or priv
    assert any("Blog Writing Guide" in t for t in emb.seen_texts)
    assert all("192.168.99.9" not in t for t in emb.seen_texts)
    assert all("Private Diary" not in t for t in emb.seen_texts)

    # Local agent FTS5 recall STILL finds local_only (but never priv)
    local_hits = idx.recall("homelab firewall")
    assert any(h.id == local_only.id for h in local_hits)
    assert all(h.id != priv.id for h in local_hits)

    # Sleep engine with cloud LLM skips both local_only and priv
    sleep_res = run_sleep_consolidation(idx, llm, mode="flash", dry_run=True)
    assert sleep_res["analyzed_notes"] == 1
    assert sleep_res["skipped_privacy_notes"] == 2
    assert all("192.168.99.9" not in p for p in llm.prompts)

    # NotebookLM export excludes both private and allow_cloud=False
    nb = export_memories(idx, fmt="notebooklm")
    assert pub.id in nb["payload"]
    assert local_only.id not in nb["payload"]
    assert priv.id not in nb["payload"]
    idx.close()


def test_multihop_merge_timeline_batch_read_and_handoff(tmp_path: Path):
    idx = _make_idx(tmp_path)
    a = idx.remember(title="Node A", content="Root node.", memory_type="project", project="p1")
    b = idx.remember(
        title="Node B",
        content="Middle node.",
        memory_type="decision",
        project="p1",
        relations=[{"target": a.id, "type": "part_of"}],
    )
    c = idx.remember(
        title="Node C",
        content="Leaf node.",
        memory_type="pattern",
        project="p1",
        relations=[{"target": b.id, "type": "depends_on"}],
    )

    # Multi-hop traversal reaches C from A at hop 2
    trav = idx.traverse_graph(a.id, depth=2)
    hop_map = {n["id"]: n["hop"] for n in trav["nodes"]}
    assert hop_map[a.id] == 0
    assert hop_map[b.id] == 1
    assert hop_map[c.id] == 2

    # Batch read updates access_count without changing markdown content_hash
    batch = idx.read_memories([a.id, b.id, "missing-id"])
    assert len(batch) == 3
    assert batch[0]["found"] is True and batch[2]["found"] is False
    refreshed_a = idx.read_memory(a.id, record_access=False)
    assert refreshed_a is not None and refreshed_a.access_count >= 1

    # Timeline around anchor
    tl = idx.timeline(anchor_id=b.id, window_days=7)
    assert tl["count"] >= 3
    assert any(e["is_anchor"] for e in tl["entries"])

    # Merge B and C -> redirects inbound links and archives sources
    d_dup = idx.remember(title="Node C duplicate", content="Extra details.", memory_type="pattern", project="p1")
    merged = idx.merge_memories(
        [c.id, d_dup.id],
        title="Node C Canonical",
        content="Unified leaf pattern.",
        summary="Unified pattern.",
    )
    assert merged["merged"] is True
    assert set(merged["archived_ids"]) == {c.id, d_dup.id}

    # Branch-aware session handoff (idempotent upsert per project+branch)
    h1 = idx.handoff_session(
        project="p1",
        branch="feat/search",
        summary="Implemented 4-way RRF.",
        decisions=["Use 768-dim Gemini embeddings"],
        abandoned_paths=["Skipped heavy Neo4j stack"],
        next_steps=["Run benchmark suite"],
    )
    h2 = idx.handoff_session(
        project="p1",
        branch="feat/search",
        summary="Finished benchmark suite.",
        next_steps=["Open PR"],
    )
    assert h1.id == h2.id
    assert h2.expires_at != ""
    idx.close()


def test_sleep_proposals_approve_reject_and_ingest_and_git_harvest(tmp_path: Path):
    llm = _MockCloudLLM(
        responses=[
            # 1) Sleep consolidation response
            {
                "links": [
                    {
                        "source_id": "dec-api-gateway",
                        "target_id": "pat-rate-limiting",
                        "relation_type": "depends_on",
                        "reason": "Gateway enforces rate limiting pattern.",
                    }
                ],
                "merges": [],
                "contradictions": [],
                "syntheses": [
                    {
                        "project": "edge",
                        "title": "Edge Platform Mental Model",
                        "summary": "Synthesis of edge gateway and rate limiting.",
                        "content": "- Gateway relies on token bucket rate limiting.",
                        "source_ids": ["dec-api-gateway", "pat-rate-limiting"],
                    }
                ],
            },
            # 2) Ingest response
            {
                "memories": [
                    {
                        "title": "Karpathy LLM Wiki Pattern",
                        "memory_type": "pattern",
                        "summary": "Compile raw sources into linked Markdown pages instead of raw RAG.",
                        "content": "- Ingest raw docs once.\n- Maintain typed wikilinks.\n- Lint periodically.",
                        "tags": ["wiki", "memory"],
                        "keywords": ["karpathy", "llm-wiki", "markdown", "compile", "ikinci-beyin"],
                        "relations": [{"target": "dec-api-gateway", "type": "related_to"}],
                    }
                ]
            },
        ]
    )
    idx = _make_idx(tmp_path, llm=llm)
    idx.remember(title="API Gateway", content="Edge proxy architecture.", memory_type="decision", project="edge")
    idx.remember(title="Rate Limiting", content="Token bucket per client.", memory_type="pattern", project="edge")

    res = run_sleep_consolidation(idx, llm, mode="flash")
    assert res["proposals_created"] == 2
    pending = list_proposals(idx.vault.vault_dir, status="pending")
    assert len(pending) == 2

    link_prop = next(p for p in pending if p["kind"] == "link")
    synth_prop = next(p for p in pending if p["kind"] == "synthesis")
    app_res = approve_proposal(idx, link_prop["id"])
    assert app_res["applied"] is True
    rej_res = reject_proposal(idx.vault.vault_dir, synth_prop["id"])
    assert rej_res["rejected"] is True
    assert len(list_proposals(idx.vault.vault_dir, status="pending")) == 0

    # Test Karpathy ingest on a real temp source file with store_raw=True
    src_doc = tmp_path / "article.md"
    src_doc.write_text("# LLM Wiki\n" + ("Long raw research article paragraph. " * 60), encoding="utf-8")
    ing = ingest_source(idx, llm, source=str(src_doc), project="edge", store_raw=True)
    assert ing["compiled_count"] == 1
    assert ing["compression_ratio"] > 5.0
    assert (idx.vault.vault_dir / ".raw" / "article.md").exists()

    # Test harvest_git_memories on a real temp git repo (deterministic mode, no LLM needed)
    repo = tmp_path / "sample-repo"
    repo.mkdir()
    subprocess.run(["git", "-C", str(repo), "init"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "dev@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Dev"], check=True)
    (repo / "app.py").write_text("print('hi')\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "."], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", "feat: add WAL checkpointing"], check=True, capture_output=True)

    harv = harvest_git_memories(idx, llm=_MockCloudLLM(), repo_path=repo, project="sample")
    assert harv["commits_analyzed"] == 1
    idx.close()


def test_connect_hooks_and_cli_hook_execution(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture):
    import io

    settings = Settings(
        vault_dir=tmp_path / "vault",
        db_path=tmp_path / "data" / "brain.db",
        skills_dir=tmp_path / "skills",
    )
    actions = connect_ides(
        settings,
        ides=("antigravity", "claude", "cursor", "windsurf", "zed"),
        install_hooks=True,
        home=tmp_path,
    )
    assert any("Antigravity lifecycle hooks" in a for a in actions)
    assert any("lifecycle hooks" in a for a in actions)

    ag_hooks = json.loads((tmp_path / ".gemini" / "config" / "hooks.json").read_text(encoding="utf-8"))
    assert ag_hooks["second-brain"]["enabled"] is True
    assert len(ag_hooks["second-brain"]["SessionStart"]) == 1
    assert "--format antigravity" in ag_hooks["second-brain"]["SessionStart"][0]["command"]

    claude_settings = json.loads((tmp_path / ".claude" / "settings.json").read_text(encoding="utf-8"))
    assert "SessionStart" in claude_settings["hooks"]
    assert "PreCompact" in claude_settings["hooks"]
    assert "Stop" in claude_settings["hooks"]
    assert (tmp_path / ".cursor" / "hooks.json").exists()
    assert (tmp_path / ".codeium" / "windsurf" / "mcp_config.json").exists()
    assert (tmp_path / ".config" / "zed" / "settings.json").exists()

    # Test `brain hook session-start --format text`
    monkeypatch.setenv("BRAIN_VAULT_DIR", str(settings.vault_dir))
    monkeypatch.setenv("BRAIN_DB_PATH", str(settings.db_path))
    monkeypatch.setenv("BRAIN_SKILLS_DIR", str(settings.skills_dir))
    monkeypatch.setattr("sys.stdin", io.StringIO(""))
    rc = cli_main(["hook", "session-start", "--project", "demo"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "[Second Brain — Active Context for 'demo']" in out

    # Test `brain hook session-start --format antigravity` with protojson stdin/stdout
    ag_stdin = json.dumps({"workspacePaths": ["/work/my-blog"], "cwd": "/work/my-blog"})
    monkeypatch.setattr("sys.stdin", io.StringIO(ag_stdin))
    rc2 = cli_main(
        [
            "hook",
            "session-start",
            "--format",
            "antigravity",
            "--vault-dir",
            str(settings.vault_dir),
            "--db-path",
            str(settings.db_path),
        ]
    )
    assert rc2 == 0
    ag_out = json.loads(capsys.readouterr().out)
    assert set(ag_out.keys()) == {"injectSteps"}
    msg = ag_out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "my-blog" in msg


@pytest.mark.anyio
async def test_rest_api_and_tailscale_auth_and_mcp_resources(tmp_path: Path):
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
        auth_token="secret-token",
        trust_tailscale_header=True,
    )
    app, mcp, idx = create_asgi_app(settings)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        # Unauthenticated /health works
        r_health = await client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["version"] == "0.4.0"

        # Unauthorized /api/recall rejected
        r_unauth = await client.get("/api/recall?q=test")
        assert r_unauth.status_code == 401

        # Tailscale WhoIs header grants access behind trusted loopback proxy
        r_save = await client.post(
            "/api/remember",
            headers={"X-Tailscale-User": "alice@tailnet"},
            json={
                "title": "REST Captured Pattern",
                "content": "Captured via Raspberry Pi REST gateway.",
                "memory_type": "pattern",
                "project": "homelab",
                "tags": ["rest"],
                "keywords": ["rest", "homelab", "capture"],
            },
        )
        assert r_save.status_code == 201
        saved_id = r_save.json()["id"]

        r_rec = await client.get(
            "/api/recall?q=homelab+capture",
            headers={"Authorization": "Bearer secret-token"},
        )
        assert r_rec.status_code == 200
        assert any(h["id"] == saved_id for h in r_rec.json()["results"])

        r_cap = await client.post(
            "/api/capture",
            headers={"Authorization": "Bearer secret-token"},
            json={"text": "Quick idea from iPhone: build local RSS reader.", "project": "homelab"},
        )
        assert r_cap.status_code == 201
        assert r_cap.json()["captured"] is True

        r_api_health = await client.get("/api/health", headers={"Authorization": "Bearer secret-token"})
        assert r_api_health.status_code == 200
        assert r_api_health.json()["counts_by_status"]["active"] >= 2

    # Check new MCP resources exist
    resources = mcp._resource_manager.list_resources()
    uris = {str(r.uri) for r in resources}
    assert "brain://projects" in uris
    assert "brain://preferences" in uris
    assert "brain://proposals" in uris
    idx.close()
