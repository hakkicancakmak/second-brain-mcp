from pathlib import Path

from second_brain.index import MemoryIndex
from second_brain.vault import MarkdownVault


def _make_index(tmp_path: Path) -> MemoryIndex:
    vault = MarkdownVault(tmp_path / "vault")
    return MemoryIndex(vault=vault, db_path=tmp_path / "data" / "brain.db", min_score=0.10)


def test_turkish_query_matches_english_memory_via_keywords(tmp_path: Path):
    idx = _make_index(tmp_path)
    idx.remember(
        title="JWT session revocation with Redis",
        content="Store revoked JTIs in Redis with TTL matching token expiry.",
        memory_type="decision",
        project="shop-api",
        tags=["auth", "redis"],
        keywords=["oturum kapatma", "logout", "token iptal", "jwt"],
    )

    hits = idx.recall("oturum kapatma", project="shop-api")
    assert len(hits) == 1
    assert hits[0].title == "JWT session revocation with Redis"


def test_project_isolation_prevents_cross_project_leakage(tmp_path: Path):
    idx = _make_index(tmp_path)
    idx.remember(
        title="Alpha billing provider",
        content="Use Stripe for Alpha billing.",
        memory_type="decision",
        project="alpha",
        keywords=["billing", "fatura", "stripe"],
    )
    idx.remember(
        title="Beta billing provider",
        content="Use Iyzico for Beta billing.",
        memory_type="decision",
        project="beta",
        keywords=["billing", "fatura", "iyzico"],
    )

    alpha_hits = idx.recall("billing fatura", project="alpha")
    assert [h.title for h in alpha_hits] == ["Alpha billing provider"]


def test_supersede_hides_old_decision_and_links_new(tmp_path: Path):
    idx = _make_index(tmp_path)
    old = idx.remember(
        title="Use SQLite for queue",
        content="Initial queue uses SQLite.",
        memory_type="decision",
        project="worker",
        keywords=["queue", "kuyruk", "sqlite"],
    )
    new = idx.supersede_memory(
        old_id=old.id,
        title="Use Redis Streams for queue",
        content="Switched queue from SQLite to Redis Streams for concurrency.",
        keywords=["queue", "kuyruk", "redis"],
    )

    hits = idx.recall("queue kuyruk", project="worker")
    assert [h.id for h in hits] == [new.id]
    assert old.id in hits[0].related_ids


def test_private_memories_never_leak_and_abstention_filters_noise(tmp_path: Path):
    idx = _make_index(tmp_path)
    idx.remember(
        title="Secret personal diary",
        content="Private personal note about salary.",
        memory_type="note",
        visibility="private",
        keywords=["salary", "maas"],
    )
    idx.remember(
        title="Docker build cache tip",
        content="Enable BuildKit for faster layer caching.",
        memory_type="pattern",
        keywords=["docker", "buildkit", "cache"],
    )

    assert idx.recall("salary maas") == []
    assert idx.recall("quantum photosynthesis astrophysics") == []
    assert idx.get_project_context("any-project") == []


def test_list_memories_filters_by_type_and_project(tmp_path: Path):
    idx = _make_index(tmp_path)
    idx.remember(
        title="Always use ruff",
        content="Format with ruff.",
        memory_type="preference",
        keywords=["ruff", "format"],
    )
    idx.remember(
        title="API uses FastAPI",
        content="Use FastAPI for REST.",
        memory_type="decision",
        project="backend",
        keywords=["fastapi", "api"],
    )
    idx.remember(
        title="Hidden private note",
        content="Secret.",
        memory_type="preference",
        visibility="private",
        keywords=["secret"],
    )

    prefs = idx.list_memories(memory_type="preference")
    assert [p.title for p in prefs] == ["Always use ruff"]

    backend_items = idx.list_memories(project="backend")
    assert [b.title for b in backend_items] == ["API uses FastAPI"]


def test_update_memory_and_auto_sync_on_manual_markdown_edit(tmp_path: Path):
    idx = _make_index(tmp_path)
    rec = idx.remember(
        title="Cache strategy",
        content="Use in-memory LRU cache.",
        memory_type="pattern",
        keywords=["cache", "lru"],
    )

    updated = idx.update_memory(
        rec.id,
        append_content="Also set TTL to 300 seconds.",
        keywords=["cache", "lru", "ttl", "onbellek"],
    )
    assert "TTL to 300 seconds" in updated.body

    hits = idx.recall("onbellek ttl")
    assert [h.id for h in hits] == [rec.id]

    # Simulate manual edit in Obsidian without calling sync_vault()
    md_path = Path(updated.file_path)
    raw = md_path.read_text(encoding="utf-8")
    md_path.write_text(raw + "\nObsidian manual addition: memcached fallback.\n", encoding="utf-8")

    manual_hits = idx.recall("memcached fallback")
    assert [h.id for h in manual_hits] == [rec.id]


def test_hygiene_report_and_prune_inactive(tmp_path: Path):
    idx = _make_index(tmp_path)
    active = idx.remember(title="Active rule", content="Keep forever.", memory_type="decision")
    old = idx.remember(title="Old bug", content="Old workaround.", memory_type="bugfix")
    idx.forget_memory(old.id, reason="no longer relevant")

    # Backdate the archived note's updated_at so it qualifies for pruning
    old_path = Path(idx.read_memory(old.id).file_path)
    old_raw = old_path.read_text(encoding="utf-8")
    old_rec = idx.read_memory(old.id)
    old_path.write_text(
        old_raw.replace(old_rec.updated_at, "2024-01-01T00:00:00Z"),
        encoding="utf-8",
    )
    idx.sync_vault()

    report = idx.hygiene_report()
    assert report["counts"]["active"] == 1
    assert report["counts"]["archived"] == 1
    assert report["total_bytes"] > 0

    dry = idx.prune_inactive(older_than_days=30, dry_run=True)
    assert dry["matched"] == 1
    assert dry["moved"] == 0
    assert old_path.exists()

    applied = idx.prune_inactive(older_than_days=30, dry_run=False)
    assert applied["moved"] == 1
    assert not old_path.exists()
    assert (tmp_path / "vault" / ".archive" / old_path.name).exists()
    # Active note is untouched and still searchable
    assert idx.read_memory(active.id) is not None
    assert idx.read_memory(old.id) is None


def test_multilingual_recall_across_european_cyrillic_arabic_and_cjk(tmp_path: Path):
    idx = _make_index(tmp_path)
    idx.remember(
        title="Große Straße Geocoding",
        content="Normalize German eszett for street address lookups.",
        memory_type="decision",
        keywords=["straße", "geocoding"],
    )
    idx.remember(
        title="Авторизация Redis",
        content="Хранить сессии в Redis с TTL.",
        memory_type="decision",
        keywords=["авторизация", "сессия"],
    )
    idx.remember(
        title="データベース認証",
        content="Postgres接続にTLSクライアント証明書を使う。",
        memory_type="decision",
        keywords=["データベース", "認証", "postgres"],
    )
    idx.remember(
        title="사용자 인증 정책",
        content="Access token 만료 시간은 15분으로 제한한다.",
        memory_type="decision",
        keywords=["사용자", "인증", "토큰"],
    )
    idx.remember(
        title="مصادقة المستخدم",
        content="استخدام رموز JWT قصيرة العمر مع التحديث الآمن.",
        memory_type="decision",
        keywords=["مصادقة", "جلسة"],
    )

    assert idx.recall("Grosse Strasse")[0].title == "Große Straße Geocoding"
    assert idx.recall("авторизация")[0].title == "Авторизация Redis"
    assert idx.recall("認証")[0].title == "データベース認証"
    assert idx.recall("사용자 인증")[0].title == "사용자 인증 정책"
    assert idx.recall("مصادقة")[0].title == "مصادقة المستخدم"


def test_get_project_context_prioritizes_global_preferences_over_project_notes(tmp_path: Path):
    idx = _make_index(tmp_path)
    # Create many project notes and bugfixes first/last so they would starve global preferences
    for i in range(8):
        idx.remember(
            title=f"Roadmap note {i}",
            content=f"Details for roadmap item {i}.",
            memory_type="note",
            project="ep",
        )
    bugfix = idx.remember(
        title="Edge case bugfix",
        content="Fixed retry loop.",
        memory_type="bugfix",
        project="ep",
    )
    global_pref = idx.remember(
        title="Global Turkish response preference",
        content="Always respond in concise Turkish.",
        memory_type="preference",
        project=None,
    )
    proj_pref = idx.remember(
        title="EP local preference",
        content="Prefer strict TypeScript.",
        memory_type="preference",
        project="ep",
    )
    pattern = idx.remember(
        title="EP retry pattern",
        content="Use exponential backoff.",
        memory_type="pattern",
        project="ep",
    )
    decision = idx.remember(
        title="EP uses SQLite WAL",
        content="Use WAL mode for concurrent reads.",
        memory_type="decision",
        project="ep",
    )
    anchor = idx.remember(
        title="EP Main Project Card",
        content="Flagship project overview.",
        memory_type="project",
        project="ep",
    )

    items = idx.get_project_context(project="ep", limit=20)
    ids = [m.id for m in items]
    assert ids[:5] == [
        anchor.id,
        decision.id,
        pattern.id,
        global_pref.id,
        proj_pref.id,
    ]
    assert bugfix.id in ids[5:]


def test_empty_summary_syncs_cleanly_at_word_boundary(tmp_path: Path):
    idx = _make_index(tmp_path)
    long_body = (
        "This architecture document explains how deterministic event replay works\n\n"
        "across distributed workers, ensuring idempotent side effects and reliable\n"
        "auditability without introducing unnecessary coordination overhead in production environments."
    )
    rec = idx.remember(
        title="Deterministic replay notes",
        content=long_body,
        memory_type="note",
        summary="",
        project="core",
    )

    listed = idx.list_memories(project="core")
    disk = idx.read_memory(rec.id)
    assert disk is not None
    assert len(listed) == 1
    assert listed[0].summary == disk.summary == rec.summary
    assert rec.summary != ""
    assert "\n" not in rec.summary
    assert len(rec.summary) <= 180
    assert rec.summary.endswith("...")

    # Confirm truncation occurred at a clean word boundary (prefix before '...' matches whole words)
    collapsed = " ".join(long_body.split())
    prefix = rec.summary[:-3]
    assert collapsed.startswith(prefix)
    assert collapsed[len(prefix)] == " "

    # Short body should not get ellipsis
    short = idx.remember(
        title="Short note",
        content="Line one.\n\nLine two.",
        summary="",
        project="core",
    )
    assert short.summary == "Line one. Line two."
    assert not short.summary.endswith("...")


def test_update_memory_reclassifies_type_and_project(tmp_path: Path):
    import pytest

    idx = _make_index(tmp_path)
    rec = idx.remember(
        title="Reusable deploy checklist",
        content="Run tests before deploy.",
        memory_type="note",
        project="alpha",
        tags=["Deploy_Checklist"],
    )
    linked = idx.remember(
        title="Alpha release guide",
        content=f"Follow [[{rec.id}]].",
        memory_type="decision",
        project="alpha",
    )

    old_path = Path(rec.file_path)
    original_created_at = rec.created_at
    assert old_path.parent.name == "notes"

    updated = idx.update_memory(
        rec.id,
        memory_type="pattern",
        project="beta",
        tags=["Deploy Checklist", "CI_CD"],
    )
    new_path = Path(updated.file_path)
    assert updated.id == rec.id
    assert updated.created_at == original_created_at
    assert updated.memory_type == "pattern"
    assert updated.project == "beta"
    assert updated.tags == ["deploy-checklist", "ci-cd"]
    assert new_path.parent.name == "patterns"
    assert new_path.exists()
    assert not old_path.exists()

    # Verify SQLite & disk & incoming link consistency
    reloaded = idx.read_memory(rec.id)
    assert reloaded is not None
    assert reloaded.memory_type == "pattern"
    assert reloaded.project == "beta"
    assert reloaded.created_at == original_created_at
    assert [m.id for m in idx.list_memories(project="beta", memory_type="pattern")] == [rec.id]
    assert idx.list_memories(project="alpha", memory_type="note") == []
    assert linked.id in idx.get_related_ids(rec.id)

    # Clearing project with "" makes it global (None); passing None leaves project unchanged
    cleared = idx.update_memory(rec.id, project="")
    assert cleared.project is None
    assert idx.read_memory(rec.id).project is None

    # Setting back to beta, then updating title with project=None preserves beta
    idx.update_memory(rec.id, project="beta")
    still_beta = idx.update_memory(rec.id, title="Updated deploy checklist", project=None)
    assert still_beta.project == "beta"

    with pytest.raises(ValueError, match="Invalid memory_type"):
        idx.update_memory(rec.id, memory_type="invalid_type")


def test_recall_word_prefix_boundary_and_tag_normalization(tmp_path: Path):
    idx = _make_index(tmp_path)
    ep_doc = idx.remember(
        title="EP roadmap checklist",
        content="Core milestones for EP platform.",
        memory_type="decision",
        tags=["  EP_Core ", "Design System", "Next.js", "ep-core"],
        keywords=["roadmap", "ep"],
    )
    repo_doc = idx.remember(
        title="Repo roadmap checklist",
        content="Core milestones for repo maintenance.",
        memory_type="decision",
        tags=["Git_Repo"],
        keywords=["roadmap", "repo"],
    )
    other_doc = idx.remember(
        title="Other roadmap checklist",
        content="Core milestones for other maintenance.",
        memory_type="decision",
        tags=["General"],
        keywords=["roadmap", "other"],
    )
    ts_doc = idx.remember(
        title="Tailscale VPN checklist",
        content="Configure tailscale mesh networking.",
        memory_type="decision",
        keywords=["tailscale", "vpn"],
    )
    wg_doc = idx.remember(
        title="Wireguard VPN checklist",
        content="Configure wireguard mesh networking.",
        memory_type="decision",
        keywords=["wireguard", "vpn"],
    )
    ai_doc = idx.remember(
        title="AI VPN checklist",
        content="Configure AI assistant networking.",
        memory_type="decision",
        keywords=["ai", "vpn"],
    )

    assert ep_doc.tags == ["ep-core", "design-system", "next.js"]
    assert repo_doc.tags == ["git-repo"]

    # "ep" alone must NOT match "repo"; "ai" alone must NOT match "tailscale"
    assert [h.id for h in idx.recall("ep")] == [ep_doc.id]
    assert [h.id for h in idx.recall("ai")] == [ai_doc.id]

    # On multi-term query "ep roadmap", repo_doc must NOT get a false "ep" field-hit boost over other_doc
    ep_hits = {h.id: h.score for h in idx.recall("ep roadmap", limit=10)}
    assert ep_hits[ep_doc.id] > ep_hits[repo_doc.id]
    assert ep_hits[repo_doc.id] == ep_hits[other_doc.id]

    # On multi-term query "ai vpn", ts_doc ("tailscale") must NOT get a false "ai" boost over wg_doc
    ai_hits = {h.id: h.score for h in idx.recall("ai vpn", limit=10)}
    assert ai_hits[ai_doc.id] > ai_hits[ts_doc.id]
    assert ai_hits[ts_doc.id] == ai_hits[wg_doc.id]

    # Tag filter works with unnormalized caller input too
    tagged_hits = idx.recall("roadmap", tags=["EP_Core", "Design System"])
    assert [h.id for h in tagged_hits] == [ep_doc.id]


def test_brain_health_reports_metrics_and_excludes_private(tmp_path: Path):
    idx = _make_index(tmp_path)
    healthy = idx.remember(
        title="Healthy decision",
        content="Valid decision body.",
        memory_type="decision",
        project="ep",
        tags=["architecture"],
    )
    untagged = idx.remember(
        title="Untagged global pref",
        content="Global preference without tags.",
        memory_type="preference",
        project=None,
    )
    archived_target = idx.remember(
        title="Archived target",
        content="Will be archived.",
        memory_type="note",
        project="ep",
        tags=["legacy"],
    )
    idx.forget_memory(archived_target.id, reason="obsolete")

    sup_old = idx.remember(
        title="Old queue choice",
        content="Old choice.",
        memory_type="decision",
        project="ep",
        tags=["queue"],
    )
    sup_new = idx.supersede_memory(
        old_id=sup_old.id,
        title="New queue choice",
        content="New choice.",
        tags=["queue"],
    )

    broken_src = idx.remember(
        title="Note with broken links",
        content="References missing and archived targets.",
        memory_type="note",
        project="ep",
        tags=["links"],
        links=["does-not-exist", archived_target.id, healthy.id],
    )

    # Private note must never appear in brain_health
    priv = idx.remember(
        title="Private secret note",
        content="Should never leak.",
        memory_type="note",
        visibility="private",
        links=["missing-private-target"],
    )

    # Create a note with an empty summary directly on disk to simulate legacy/manual vault state
    no_summary_path = tmp_path / "vault" / "notes" / "note-empty-summary.md"
    no_summary_path.write_text(
        "---\nid: note-empty-summary\ntitle: Empty summary note\ntype: note\nproject: ep\n"
        "status: active\nvisibility: shared\nsummary: ''\ntags:\n- manual\nkeywords: []\nlinks: []\n"
        "created_at: '2026-01-01T00:00:00Z'\nupdated_at: '2026-01-01T00:00:00Z'\n---\n\nBody text.\n",
        encoding="utf-8",
    )

    health = idx.brain_health()
    assert health["counts_by_status"] == {"active": 5, "superseded": 1, "archived": 1}
    assert health["counts_by_type"] == {"decision": 2, "preference": 1, "note": 2}
    assert health["counts_by_project"] == {"ep": 4, "global": 1}
    assert health["missing_summary_ids"] == ["note-empty-summary"]
    assert health["untagged_ids"] == [untagged.id]
    assert priv.id not in health["untagged_ids"]
    assert all(f["id"] != priv.id for f in health["largest_files"])
    assert len(health["largest_files"]) == 5
    assert health["total_bytes"] > 0

    broken = {(b["source_id"], b["target_id"]) for b in health["broken_links"]}
    assert (broken_src.id, "does-not-exist") in broken
    assert (broken_src.id, archived_target.id) in broken
    assert (sup_new.id, sup_old.id) not in broken
    assert (broken_src.id, healthy.id) not in broken
    assert all(b["source_id"] != priv.id for b in health["broken_links"])

    # Verify broken_links is capped to 20
    many_links = [f"missing-{i:02d}" for i in range(25)]
    idx.remember(
        title="Many broken links",
        content="Lots of broken links.",
        memory_type="note",
        project="ep",
        tags=["test"],
        links=many_links,
    )
    capped = idx.brain_health()
    assert len(capped["broken_links"]) == 20
