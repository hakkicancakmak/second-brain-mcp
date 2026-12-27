"""Karpathy LLM Wiki source compiler (`brain ingest`) and Git history harvester (`brain harvest-git`).

Compiles raw URLs, Markdown/text documents, PDFs, diagrams/screenshots, or audio captures
into concise atomic 10-30 line Second Brain memories with auto-linked typed relations,
while optionally storing raw binaries in `vault/.raw/` or a custom Google Drive `BRAIN_RAW_DIR`.
"""

from __future__ import annotations

import json
import mimetypes
import re
import shutil
import subprocess
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .index import MemoryIndex
from .llm import LLMClient
from .models import VALID_MEMORY_TYPES, MemoryType
from .security import detect_secret
from .sleep_engine import save_proposal

_BINARY_MIMES = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".pdf": "application/pdf",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
}


class _HTMLTextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._in_title = False
        self.title = ""
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip = True
        elif t == "title":
            self._in_title = True

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style", "noscript", "svg"):
            self._skip = False
        elif t == "title":
            self._in_title = False

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        cleaned = data.strip()
        if not cleaned:
            return
        if self._in_title and not self.title:
            self.title = cleaned
        self._chunks.append(cleaned)

    def get_text(self) -> str:
        return "\n".join(self._chunks)


def _fetch_url_text(url: str) -> tuple[str, str]:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "SecondBrainMCP/0.4 (+https://github.com/hakkicancakmak/second-brain-mcp)"},
    )
    with urllib.request.urlopen(req, timeout=20.0) as resp:
        raw_bytes = resp.read(2_000_000)
        ctype = (resp.headers.get("Content-Type") or "").lower()
    text = raw_bytes.decode("utf-8", errors="replace")
    if "html" in ctype or "<html" in text[:500].lower():
        parser = _HTMLTextExtractor()
        parser.feed(text)
        return parser.title or url, parser.get_text()
    return url, text


def _existing_catalog(index: MemoryIndex, *, is_cloud: bool) -> str:
    items = index.list_memories(limit=50)
    lines: list[str] = []
    for m in items:
        if is_cloud:
            rec = index.read_memory(m.id, record_access=False)
            if rec is not None and not rec.allow_cloud:
                continue
        lines.append(f"- {m.id} ({m.memory_type}, proj={m.project or 'global'}): {m.title}")
    return "\n".join(lines)


def ingest_source(
    index: MemoryIndex,
    llm: LLMClient,
    *,
    source: str = "",
    raw_text: str = "",
    raw_bytes: bytes | None = None,
    mime_type: str = "",
    project: str | None = None,
    store_raw: bool = False,
    raw_dir: Path | None = None,
    allow_cloud: bool = True,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Compile a URL, local file (text/PDF/image/audio), or raw capture into atomic Second Brain memories."""
    source_label = source.strip() or "inline-capture"
    source_refs: list[str] = []
    input_chars = 0
    parts: list[dict[str, Any]] = []
    extracted_title = ""
    extracted_text = ""

    if raw_bytes is not None and mime_type:
        input_chars = len(raw_bytes)
        parts.append({"bytes": raw_bytes, "mime_type": mime_type})
        if raw_text.strip():
            parts.append({"text": raw_text.strip()})
            extracted_text = raw_text.strip()
        source_refs.append(source_label)
    elif raw_text.strip():
        extracted_text = raw_text.strip()
        input_chars = len(extracted_text)
        source_refs.append(source_label)
    elif source_label.startswith(("http://", "https://")):
        extracted_title, extracted_text = _fetch_url_text(source_label)
        input_chars = len(extracted_text)
        source_refs.append(source_label)
    else:
        src_path = Path(source_label).expanduser().resolve()
        if not src_path.is_file():
            raise FileNotFoundError(f"Source file not found: {src_path}")
        ext = src_path.suffix.lower()
        source_refs.append(str(src_path))
        if store_raw:
            dest_root = raw_dir or (index.vault.vault_dir / ".raw")
            dest_root.mkdir(parents=True, exist_ok=True)
            copied = dest_root / src_path.name
            if copied != src_path:
                shutil.copy2(src_path, copied)
            source_refs.append(f"raw:{copied.name}")

        if ext in _BINARY_MIMES:
            bdata = src_path.read_bytes()
            if len(bdata) > 18_000_000:
                raise ValueError("Inline multimodal file exceeds 18 MB limit.")
            input_chars = len(bdata)
            parts.append({"bytes": bdata, "mime_type": _BINARY_MIMES[ext]})
            extracted_title = src_path.stem.replace("-", " ").replace("_", " ").title()
        else:
            extracted_text = src_path.read_text(encoding="utf-8", errors="replace")
            input_chars = len(extracted_text)
            extracted_title = src_path.stem.replace("-", " ").replace("_", " ").title()
            detected_mime = mimetypes.guess_type(str(src_path))[0] or "text/plain"
            if detected_mime != "text/plain":
                source_refs.append(f"mime:{detected_mime}")

    compiled_notes: list[dict[str, Any]] = []
    llm_usage: dict[str, int] = {}

    if llm.available() and allow_cloud or (llm.available() and not getattr(llm, "is_cloud", False)):
        catalog = _existing_catalog(index, is_cloud=bool(getattr(llm, "is_cloud", False)))
        prompt = (
            "You are the Karpathy LLM Wiki compiler for a developer's Second Brain.\n"
            "Distill the provided raw source into 1 to 3 concise, atomic Markdown memories (10-25 lines each).\n"
            "Rules:\n"
            "- Never dump raw prose; synthesize durable facts, decisions, architecture, patterns, or learnings.\n"
            "- Provide 5-8 bilingual (Turkish + English) single/two-word `keywords` and 3-5 lowercase English kebab-case `tags`.\n"
            "- Link to any relevant existing memories from the catalog below via typed `relations`.\n"
            "- Return strict JSON:\n"
            "{\n"
            '  "memories": [\n'
            "    {\n"
            '      "title": "...",\n'
            '      "memory_type": "note|pattern|decision|bugfix|project|preference",\n'
            '      "summary": "1-2 concise sentences",\n'
            '      "content": "Concise structured Markdown (10-25 lines)",\n'
            '      "tags": ["tag-one", "tag-two"],\n'
            '      "keywords": ["kw1", "kw2", "..."],\n'
            '      "relations": [{"target": "existing-id", "type": "related_to|part_of|depends_on"}]\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"Source reference: {source_label}\n"
            f"Default project: {project or 'global'}\n\n"
            f"Existing Memory Catalog (for linking):\n{catalog}\n"
        )
        if parts:
            data = llm.generate_multimodal_json(prompt, parts, profile="fast", max_tokens=4096)
        else:
            data = llm.generate_json(
                prompt + "\n\nRaw Source Content:\n" + extracted_text[:32000],
                profile="fast",
                max_tokens=4096,
            )
        llm_usage = dict(getattr(llm, "last_usage", {}) or {})
        if isinstance(data, dict) and isinstance(data.get("memories"), list):
            compiled_notes = [m for m in data["memories"] if isinstance(m, dict)]
    else:
        # Deterministic zero-API-key fallback compiler
        lines = [ln.strip() for ln in extracted_text.splitlines() if ln.strip()]
        heading = extracted_title or (lines[0].lstrip("# ").strip() if lines else "Ingested Source")
        bullets = lines[:20]
        body = "\n".join(f"- {ln[:220]}" if not ln.startswith(("-", "#", "*")) else ln for ln in bullets)
        words = [w for w in re.findall(r"[a-zA-Z0-9_-]{4,}", heading.lower())][:6]
        compiled_notes = [
            {
                "title": heading[:120],
                "memory_type": "note",
                "summary": (lines[0] if lines else heading)[:200],
                "content": body or heading,
                "tags": ["ingested"],
                "keywords": words or ["ingested", "source"],
                "relations": [],
            }
        ]

    saved_ids: list[str] = []
    skipped_secrets = 0
    output_chars = 0
    preview: list[dict[str, Any]] = []

    for note in compiled_notes[:3]:
        title = str(note.get("title") or "").strip()
        content = str(note.get("content") or "").strip()
        summary = str(note.get("summary") or "").strip()
        if not title or not content:
            continue
        if detect_secret(title, summary, content):
            skipped_secrets += 1
            continue
        raw_type = str(note.get("memory_type") or "note").strip().lower()
        mtype: MemoryType = raw_type if raw_type in VALID_MEMORY_TYPES else "note"  # type: ignore[assignment]
        output_chars += len(content)
        note_payload = {
            "title": title,
            "memory_type": mtype,
            "summary": summary,
            "content": content,
            "project": project,
            "tags": note.get("tags") if isinstance(note.get("tags"), list) else ["ingested"],
            "keywords": note.get("keywords") if isinstance(note.get("keywords"), list) else [],
            "relations": note.get("relations") if isinstance(note.get("relations"), list) else [],
            "source_refs": source_refs,
            "allow_cloud": allow_cloud,
        }
        preview.append(note_payload)
        if not dry_run:
            dup = index.find_duplicate(title=title, project=project, memory_type=mtype)
            if dup is not None:
                rec = index.update_memory(
                    dup.id,
                    content=content,
                    summary=summary,
                    tags=note_payload["tags"],
                    keywords=note_payload["keywords"],
                    relations=note_payload["relations"],
                    source_refs=source_refs,
                )
            else:
                rec = index.remember(
                    title=title,
                    content=content,
                    memory_type=mtype,
                    summary=summary,
                    project=project,
                    tags=note_payload["tags"],
                    keywords=note_payload["keywords"],
                    relations=note_payload["relations"],
                    source_refs=source_refs,
                    allow_cloud=allow_cloud,
                )
            saved_ids.append(rec.id)

    compression_ratio = round(input_chars / max(1, output_chars), 2) if output_chars > 0 else 0.0
    return {
        "source": source_label,
        "dry_run": dry_run,
        "input_chars": input_chars,
        "output_chars": output_chars,
        "compression_ratio": compression_ratio,
        "compiled_count": len(preview),
        "saved_ids": saved_ids,
        "skipped_secrets": skipped_secrets,
        "llm_usage": llm_usage,
        "preview": preview if dry_run else [{"title": p["title"], "memory_type": p["memory_type"]} for p in preview],
    }


def harvest_git_memories(
    index: MemoryIndex,
    llm: LLMClient,
    repo_path: Path,
    *,
    since: str = "30 days ago",
    project: str | None = None,
    max_commits: int = 25,
    apply: bool = False,
) -> dict[str, Any]:
    """Extract architectural decisions and bugfixes from recent Git commits into `.proposals/` (or directly)."""
    repo = repo_path.expanduser().resolve()
    proj_name = project or repo.name

    proc = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "log",
            f"--since={since}",
            f"-n{max(1, min(max_commits, 60))}",
            "--stat",
            "--pretty=format:===COMMIT %h | %ad | %s===%n%b",
            "--date=short",
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git log failed in {repo}: {proc.stderr.strip()}")

    git_log = proc.stdout.strip()
    if not git_log:
        return {"repo": str(repo), "project": proj_name, "commits_analyzed": 0, "drafts": []}

    commit_headers = re.findall(r"===COMMIT ([0-9a-f]+) \| ([^|]+) \| (.+)===", git_log)
    drafts: list[dict[str, Any]] = []
    llm_usage: dict[str, int] = {}

    if llm.available():
        prompt = (
            f"Analyze the following git log from repository `{proj_name}`.\n"
            "Extract at most 3 high-signal, lasting engineering memories (architectural `decision`, non-obvious `bugfix`, or reusable `pattern`).\n"
            "Ignore trivial docs/formatting commits.\n"
            "Return JSON:\n"
            "{\n"
            '  "drafts": [\n'
            "    {\n"
            '      "title": "...",\n'
            '      "memory_type": "decision|bugfix|pattern",\n'
            '      "summary": "1-2 sentences",\n'
            '      "content": "Concise Markdown (8-20 lines)",\n'
            '      "tags": ["..."],\n'
            '      "keywords": ["..."],\n'
            '      "source_refs": ["commit:<hash>", "path/to/file"]\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            f"Git Log:\n{git_log[:24000]}"
        )
        data = llm.generate_json(prompt, profile="fast", max_tokens=3072)
        llm_usage = dict(getattr(llm, "last_usage", {}) or {})
        if isinstance(data, dict) and isinstance(data.get("drafts"), list):
            drafts = [d for d in data["drafts"] if isinstance(d, dict)]
    else:
        for chash, cdate, csubj in commit_headers[:5]:
            low = csubj.lower()
            if low.startswith(("feat:", "fix:", "security:")):
                mtype = "bugfix" if low.startswith("fix:") else "decision"
                drafts.append(
                    {
                        "title": csubj[:120],
                        "memory_type": mtype,
                        "summary": f"Commit {chash} ({cdate.strip()}): {csubj}",
                        "content": f"- **Commit:** `{chash}` ({cdate.strip()})\n- **Change:** {csubj}",
                        "tags": [mtype, "git-harvest"],
                        "keywords": [proj_name, chash, mtype, "commit"],
                        "source_refs": [f"commit:{chash}"],
                    }
                )

    emitted: list[dict[str, Any]] = []
    for d in drafts[:5]:
        title = str(d.get("title") or "").strip()
        content = str(d.get("content") or "").strip()
        if not title or not content or detect_secret(title, content):
            continue
        if apply:
            raw_type = str(d.get("memory_type") or "decision").strip().lower()
            mtype: MemoryType = raw_type if raw_type in VALID_MEMORY_TYPES else "decision"  # type: ignore[assignment]
            rec = index.remember(
                title=title,
                content=content,
                memory_type=mtype,
                summary=str(d.get("summary") or ""),
                project=proj_name,
                tags=d.get("tags") or ["git-harvest"],
                keywords=d.get("keywords") or [proj_name, mtype],
                source_refs=d.get("source_refs") or [],
            )
            emitted.append({"saved_id": rec.id, "title": rec.title})
        else:
            prop = save_proposal(
                index.vault.vault_dir,
                {
                    "kind": "draft",
                    "project": proj_name,
                    "title": title,
                    "memory_type": str(d.get("memory_type") or "decision"),
                    "summary": str(d.get("summary") or ""),
                    "content": content,
                    "tags": d.get("tags") or ["git-harvest"],
                    "keywords": d.get("keywords") or [],
                    "source_refs": d.get("source_refs") or [],
                    "reason": f"Harvested from git history of {proj_name}",
                },
            )
            emitted.append({"proposal_id": prop["id"], "title": title})

    return {
        "repo": str(repo),
        "project": proj_name,
        "commits_analyzed": len(commit_headers),
        "applied": apply,
        "count": len(emitted),
        "items": emitted,
        "llm_usage": llm_usage,
    }
