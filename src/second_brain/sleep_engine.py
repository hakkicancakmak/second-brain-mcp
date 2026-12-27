"""Sleep-Time Compute (`brain sleep`) consolidation engine and human-in-the-loop proposals queue.

Inspired by Letta Sleep-Time Compute, Hindsight `reflect`, and `mcp-memory-service` dreaming:
- Runs asynchronously (e.g. nightly cron on Raspberry Pi 5 or manually via `brain sleep`)
- Strictly skips `visibility == 'private'` and `allow_cloud == False` notes when using cloud LLMs
- Supports immediate Gemini Flash / Ollama mode AND Gemini Batch API (50% discount)
- Never silently overwrites notes: writes reviewable proposals to `vault/.proposals/` and
  optionally sends a clickable push notification (e.g. `https://gateway.local/api/push/notify`).
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from .embeddings import cosine_similarity
from .index import MemoryIndex
from .llm import GeminiLLMClient, LLMClient, send_push_notification
from .models import VALID_MEMORY_TYPES, MemoryRecord, MemoryType
from .security import detect_secret
from .text_utils import extract_words, normalize_text
from .vault import utc_now_iso


def proposals_dir(vault_dir: Path) -> Path:
    return vault_dir / ".proposals"


def list_proposals(vault_dir: Path, *, status: str = "pending") -> list[dict[str, Any]]:
    """List pending, applied, or rejected consolidation proposals."""
    base = proposals_dir(vault_dir)
    if status == "applied":
        target = base / ".applied"
    elif status == "rejected":
        target = base / ".rejected"
    else:
        target = base
    if not target.exists():
        return []
    items: list[dict[str, Any]] = []
    for fp in sorted(target.glob("prop-*.json"), reverse=True):
        try:
            obj = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                items.append(obj)
        except Exception:
            continue
    return items


def save_proposal(vault_dir: Path, proposal: dict[str, Any]) -> dict[str, Any]:
    """Persist a consolidation proposal atomically under `vault/.proposals/` (idempotent by fingerprint)."""
    pdir = proposals_dir(vault_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    kind = str(proposal.get("kind") or "note").strip().lower()
    fp_seed = json.dumps(
        {
            "kind": kind,
            "source_ids": sorted(proposal.get("source_ids") or []),
            "target_id": proposal.get("target_id", ""),
            "title": proposal.get("title", ""),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    digest = hashlib.sha256(fp_seed.encode("utf-8")).hexdigest()[:10]
    prop_id = f"prop-{kind}-{digest}"
    payload = {
        "id": prop_id,
        "status": "pending",
        "created_at": utc_now_iso(),
        **proposal,
    }
    out_file = pdir / f"{prop_id}.json"
    out_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return payload


def _collect_eligible_records(
    index: MemoryIndex,
    *,
    is_cloud_llm: bool,
    project: str | None = None,
) -> tuple[list[MemoryRecord], int]:
    """Return active non-private records eligible for analysis plus count skipped for privacy."""
    index.maybe_sync_vault()
    records = index.vault.scan_all()
    eligible: list[MemoryRecord] = []
    skipped_privacy = 0
    proj_lower = project.strip().lower() if project else None

    for rec in records:
        if rec.status != "active":
            continue
        if rec.visibility == "private":
            skipped_privacy += 1
            continue
        if proj_lower and (rec.project or "").lower() != proj_lower:
            continue
        if is_cloud_llm and not rec.allow_cloud:
            skipped_privacy += 1
            continue
        eligible.append(rec)
    return eligible, skipped_privacy


def _find_candidate_pairs(
    index: MemoryIndex,
    records: list[MemoryRecord],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute near-duplicate candidates and unlinked semantically-related pairs locally."""
    by_id = {r.id: r for r in records}
    vecs: dict[str, list[float]] = {}
    with index._lock:
        for row in index._conn.execute("SELECT id, vector_json FROM memory_embeddings").fetchall():
            if row["id"] in by_id:
                try:
                    vecs[row["id"]] = json.loads(row["vector_json"])
                except Exception:
                    pass

    existing_edges: set[tuple[str, str]] = set()
    for r in records:
        for tgt in r.links:
            existing_edges.add((r.id, tgt))
            existing_edges.add((tgt, r.id))

    dup_candidates: list[dict[str, Any]] = []
    link_candidates: list[dict[str, Any]] = []

    tok_map = {
        r.id: extract_words(normalize_text(f"{r.title} {' '.join(r.keywords)} {' '.join(r.tags)}"))
        for r in records
    }

    for i in range(len(records)):
        a = records[i]
        for j in range(i + 1, len(records)):
            b = records[j]
            toks_a, toks_b = tok_map[a.id], tok_map[b.id]
            union = toks_a | toks_b
            lex_sim = (len(toks_a & toks_b) / len(union)) if union else 0.0
            sem_sim = (
                cosine_similarity(vecs[a.id], vecs[b.id])
                if (a.id in vecs and b.id in vecs)
                else 0.0
            )
            combined = max(lex_sim, sem_sim)

            same_proj = (a.project or "").lower() == (b.project or "").lower()
            if same_proj and (lex_sim >= 0.45 or sem_sim >= 0.84):
                dup_candidates.append(
                    {
                        "a": a.id,
                        "b": b.id,
                        "lex_sim": round(lex_sim, 3),
                        "sem_sim": round(sem_sim, 3),
                        "score": round(combined, 3),
                    }
                )
            elif (a.id, b.id) not in existing_edges and (sem_sim >= 0.72 or (same_proj and lex_sim >= 0.28)):
                link_candidates.append(
                    {
                        "a": a.id,
                        "b": b.id,
                        "lex_sim": round(lex_sim, 3),
                        "sem_sim": round(sem_sim, 3),
                        "score": round(combined, 3),
                    }
                )

    dup_candidates.sort(key=lambda x: x["score"], reverse=True)
    link_candidates.sort(key=lambda x: x["score"], reverse=True)
    return dup_candidates[:8], link_candidates[:12]


def _build_sleep_prompt(
    records: list[MemoryRecord],
    dup_candidates: list[dict[str, Any]],
    link_candidates: list[dict[str, Any]],
) -> str:
    catalog_lines = [
        f"- id={r.id} | type={r.memory_type} | project={r.project or 'global'} | title={r.title} | summary={r.summary[:220]}"
        for r in records[:80]
    ]
    return (
        "You are the Sleep-Time Compute consolidation engine for a developer's personal Second Brain.\n"
        "Analyze the active memory catalog below and identify ONLY high-confidence improvements:\n"
        "1. `merges`: pairs of memories that truly duplicate/overlap and should be merged.\n"
        "2. `contradictions`: pairs of active decisions/preferences that conflict with each other.\n"
        "3. `links`: missing typed graph relations (`part_of`, `depends_on`, `fixes`, `causes`, `related_to`) between closely related notes.\n"
        "4. `syntheses`: at most 2 concise project-level mental-model syntheses summarizing the current architectural state of major projects.\n\n"
        "Strict rules:\n"
        "- Never invent IDs not in the catalog.\n"
        "- Keep syntheses concise (8-16 bullet lines).\n"
        "- Return JSON matching:\n"
        "{\n"
        '  "merges": [{"source_ids": ["id1", "id2"], "title": "...", "summary": "...", "content": "...", "reason": "..."}],\n'
        '  "contradictions": [{"source_id": "id1", "target_id": "id2", "reason": "...", "recommendation": "..."}],\n'
        '  "links": [{"source_id": "id1", "target_id": "id2", "relation_type": "depends_on", "reason": "..."}],\n'
        '  "syntheses": [{"project": "...", "title": "...", "summary": "...", "content": "...", "source_ids": ["id1", "id2"]}]\n'
        "}\n\n"
        "Active Memory Catalog:\n"
        + "\n".join(catalog_lines)
        + "\n\nLocal Near-Duplicate Candidates:\n"
        + json.dumps(dup_candidates, ensure_ascii=False)
        + "\n\nLocal Unlinked Related Candidates:\n"
        + json.dumps(link_candidates, ensure_ascii=False)
    )


def run_sleep_consolidation(
    index: MemoryIndex,
    llm: LLMClient,
    *,
    project: str | None = None,
    mode: str = "flash",
    dry_run: bool = False,
    notify_url: str = "",
    notify_token: str = "",
) -> dict[str, Any]:
    """Run Sleep-Time Compute consolidation and save reviewable proposals to `vault/.proposals/`."""
    is_cloud = bool(getattr(llm, "is_cloud", False))
    eligible, skipped_privacy = _collect_eligible_records(
        index, is_cloud_llm=is_cloud, project=project
    )
    dup_candidates, link_candidates = _find_candidate_pairs(index, eligible)
    valid_ids = {r.id for r in eligible}

    created_proposals: list[dict[str, Any]] = []
    batch_job: dict[str, Any] | None = None
    llm_usage: dict[str, int] = {}

    if mode == "batch" and isinstance(llm, GeminiLLMClient) and llm.available():
        prompt = _build_sleep_prompt(eligible, dup_candidates, link_candidates)
        req_body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.1, "responseMimeType": "application/json"},
        }
        if not dry_run:
            batch_job = llm.submit_batch(
                [{"key": "sleep-consolidation", "request": req_body}],
                display_name="second-brain-sleep",
                profile="fast",
            )
            pdir = proposals_dir(index.vault.vault_dir)
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / "_last_batch_job.json").write_text(
                json.dumps(batch_job, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        return {
            "mode": "batch",
            "dry_run": dry_run,
            "analyzed_notes": len(eligible),
            "skipped_privacy_notes": skipped_privacy,
            "batch_job": batch_job,
        }

    raw_plan: dict[str, Any] = {"merges": [], "contradictions": [], "links": [], "syntheses": []}
    if llm.available() and eligible:
        prompt = _build_sleep_prompt(eligible, dup_candidates, link_candidates)
        profile = "smart" if mode == "smart" else "fast"
        data = llm.generate_json(prompt, profile=profile, max_tokens=4096)
        if isinstance(data, dict):
            raw_plan = data
        llm_usage = dict(getattr(llm, "last_usage", {}) or {})
    else:
        # Pure deterministic fallback when no LLM is configured
        for cand in link_candidates[:5]:
            raw_plan["links"].append(
                {
                    "source_id": cand["a"],
                    "target_id": cand["b"],
                    "relation_type": "related_to",
                    "reason": f"High local similarity (lex={cand['lex_sim']}, sem={cand['sem_sim']}).",
                }
            )
        for cand in dup_candidates[:3]:
            raw_plan["merges"].append(
                {
                    "source_ids": [cand["a"], cand["b"]],
                    "title": "",
                    "summary": "",
                    "content": "",
                    "reason": f"Potential near-duplicate (lex={cand['lex_sim']}, sem={cand['sem_sim']}).",
                }
            )

    def _emit(prop: dict[str, Any]) -> None:
        if dry_run:
            created_proposals.append(prop)
        else:
            created_proposals.append(save_proposal(index.vault.vault_dir, prop))

    for item in (raw_plan.get("links") or [])[:10]:
        src = str(item.get("source_id") or "").strip()
        dst = str(item.get("target_id") or "").strip()
        rtype = str(item.get("relation_type") or "related_to").strip().lower()
        if src in valid_ids and dst in valid_ids and src != dst:
            _emit(
                {
                    "kind": "link",
                    "source_ids": [src],
                    "target_id": dst,
                    "relation_type": rtype,
                    "reason": str(item.get("reason") or ""),
                }
            )

    for item in (raw_plan.get("contradictions") or [])[:5]:
        src = str(item.get("source_id") or "").strip()
        dst = str(item.get("target_id") or "").strip()
        if src in valid_ids and dst in valid_ids and src != dst:
            _emit(
                {
                    "kind": "contradiction",
                    "source_ids": [src],
                    "target_id": dst,
                    "relation_type": "contradicts",
                    "reason": str(item.get("reason") or ""),
                    "recommendation": str(item.get("recommendation") or ""),
                }
            )

    for item in (raw_plan.get("merges") or [])[:5]:
        sids = [str(x).strip() for x in (item.get("source_ids") or []) if str(x).strip() in valid_ids]
        if len(sids) >= 2:
            _emit(
                {
                    "kind": "merge",
                    "source_ids": sids,
                    "title": str(item.get("title") or ""),
                    "summary": str(item.get("summary") or ""),
                    "content": str(item.get("content") or ""),
                    "reason": str(item.get("reason") or ""),
                }
            )

    for item in (raw_plan.get("syntheses") or [])[:3]:
        title = str(item.get("title") or "").strip()
        content = str(item.get("content") or "").strip()
        sids = [str(x).strip() for x in (item.get("source_ids") or []) if str(x).strip() in valid_ids]
        if title and content and not detect_secret(title, content):
            _emit(
                {
                    "kind": "synthesis",
                    "project": str(item.get("project") or "").strip() or None,
                    "title": title,
                    "summary": str(item.get("summary") or "").strip(),
                    "content": content,
                    "source_ids": sids,
                    "reason": "Sleep-Time Mental Model Synthesis (reflect)",
                }
            )

    push_result: dict[str, Any] = {"sent": False}
    if notify_url and created_proposals and not dry_run:
        push_result = send_push_notification(
            notify_url,
            title="Second Brain: Gece Konsolidasyonu Hazır",
            body=f"{len(created_proposals)} öneri ({len(eligible)} not analiz edildi, {skipped_privacy} yerel/özel korundu).",
            link="https://brain.home",
            token=notify_token,
        )

    return {
        "mode": mode,
        "llm_provider": llm.provider,
        "dry_run": dry_run,
        "analyzed_notes": len(eligible),
        "skipped_privacy_notes": skipped_privacy,
        "proposals_created": len(created_proposals),
        "proposals": created_proposals,
        "llm_usage": llm_usage,
        "push_notification": push_result,
    }


def approve_proposal(index: MemoryIndex, proposal_id: str) -> dict[str, Any]:
    """Approve and atomically apply a pending proposal from `vault/.proposals/`."""
    pdir = proposals_dir(index.vault.vault_dir)
    fp = pdir / f"{proposal_id}.json"
    if not fp.exists():
        return {"applied": False, "error": f"Proposal not found: {proposal_id}"}

    prop = json.loads(fp.read_text(encoding="utf-8"))
    kind = str(prop.get("kind") or "")
    outcome: dict[str, Any] = {}

    if kind in ("link", "contradiction"):
        src_ids = prop.get("source_ids") or []
        dst = str(prop.get("target_id") or "").strip()
        rtype = "contradicts" if kind == "contradiction" else str(prop.get("relation_type") or "related_to")
        if not src_ids or not dst:
            return {"applied": False, "error": "Invalid link proposal"}
        src_rec = index.read_memory(src_ids[0], record_access=False)
        if src_rec is None or src_rec.visibility == "private":
            return {"applied": False, "error": f"Source memory missing/private: {src_ids[0]}"}
        new_rels = [*src_rec.relations, {"target": dst, "type": rtype}]
        new_links = [*src_rec.links, dst]
        updated = index.update_memory(src_rec.id, links=new_links, relations=new_rels)
        outcome = {"updated_id": updated.id, "added_relation": {"target": dst, "type": rtype}}

    elif kind == "merge":
        sids = list(prop.get("source_ids") or [])
        title = str(prop.get("title") or "").strip()
        content = str(prop.get("content") or "").strip()
        if not title or not content:
            return {"applied": False, "error": "Merge proposal requires title and content before approval."}
        if detect_secret(title, content):
            return {"applied": False, "error": "Refused: secret detected in proposal."}
        outcome = index.merge_memories(
            sids,
            title=title,
            content=content,
            summary=str(prop.get("summary") or ""),
        )

    elif kind in ("synthesis", "draft"):
        title = str(prop.get("title") or "").strip()
        content = str(prop.get("content") or "").strip()
        if not title or not content:
            return {"applied": False, "error": "Synthesis/draft proposal missing title or content."}
        if detect_secret(title, content):
            return {"applied": False, "error": "Refused: secret detected in proposal."}
        raw_type = str(prop.get("memory_type") or "note").strip().lower()
        mtype: MemoryType = raw_type if raw_type in VALID_MEMORY_TYPES else "note"  # type: ignore[assignment]
        sids = list(prop.get("source_ids") or [])
        rels = [{"target": sid, "type": "part_of" if kind == "synthesis" else "related_to"} for sid in sids]
        dup = index.find_duplicate(title=title, project=prop.get("project"), memory_type=mtype)
        if dup is not None:
            rec = index.update_memory(
                dup.id,
                content=content,
                summary=str(prop.get("summary") or ""),
                links=sids or None,
                relations=rels or None,
            )
            outcome = {"updated_id": rec.id}
        else:
            rec = index.remember(
                title=title,
                content=content,
                memory_type=mtype,
                summary=str(prop.get("summary") or ""),
                project=prop.get("project"),
                tags=prop.get("tags") or (["synthesis", "mental-model"] if kind == "synthesis" else ["harvest"]),
                keywords=prop.get("keywords") or [title.lower(), "synthesis", "mental model"],
                links=sids,
                relations=rels,
                source_refs=prop.get("source_refs") or [],
            )
            outcome = {"created_id": rec.id}
    else:
        return {"applied": False, "error": f"Unknown proposal kind: {kind}"}

    applied_dir = pdir / ".applied"
    applied_dir.mkdir(parents=True, exist_ok=True)
    prop["status"] = "applied"
    prop["applied_at"] = utc_now_iso()
    prop["outcome"] = outcome
    (applied_dir / fp.name).write_text(json.dumps(prop, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fp.unlink(missing_ok=True)
    return {"applied": True, "proposal_id": proposal_id, "outcome": outcome}


def reject_proposal(vault_dir: Path, proposal_id: str) -> dict[str, Any]:
    """Reject and archive a pending proposal without modifying the vault."""
    pdir = proposals_dir(vault_dir)
    fp = pdir / f"{proposal_id}.json"
    if not fp.exists():
        return {"rejected": False, "error": f"Proposal not found: {proposal_id}"}
    rej_dir = pdir / ".rejected"
    rej_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(fp), str(rej_dir / fp.name))
    return {"rejected": True, "proposal_id": proposal_id}
