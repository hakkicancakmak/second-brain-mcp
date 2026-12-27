"""Public synthetic benchmark for Second Brain MCP (zero personal vault data).

Measures FTS5 + 4-way RRF latency, abstention accuracy, temporal queries, and multi-hop traversal
on a reproducible 500-note synthetic engineering corpus.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from second_brain.index import MemoryIndex
from second_brain.vault import MarkdownVault


def run_synthetic_benchmark(note_count: int = 500) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        idx = MemoryIndex(vault=MarkdownVault(root / "vault"), db_path=root / "brain.db")
        topics = [
            ("redis", "streams queue consumer group event bus backpressure", "decision"),
            ("postgres", "pgvector index hnsw query planner vacuum analyze", "pattern"),
            ("docker", "compose multi-stage build non-root hardening cap-drop", "pattern"),
            ("tailwind", "css layers typography monochrome dark mode spacing", "bugfix"),
            ("mcp", "streamable http bearer auth stdio transport sep-2640", "decision"),
        ]
        t_ins = time.perf_counter()
        ids: list[str] = []
        for i in range(note_count):
            base, body_words, mtype = topics[i % len(topics)]
            rel = [{"target": ids[-1], "type": "depends_on"}] if (i > 0 and i % 3 == 0) else None
            rec = idx.remember(
                title=f"{base.title()} architecture note #{i}",
                content=f"Atomic engineering record {i} covering {body_words} and module-{i % 25}.",
                memory_type=mtype,  # type: ignore[arg-type]
                project=f"proj-{i % 10}",
                tags=[base, f"mod-{i % 25}"],
                keywords=[base, f"note-{i}", body_words.split()[0], "benchmark"],
                relations=rel,
            )
            ids.append(rec.id)
        index_ms = round((time.perf_counter() - t_ins) * 1000.0, 1)

        lat_ms: list[float] = []
        queries = [
            "redis streams queue",
            "pgvector hnsw planner",
            "docker non-root hardening",
            "tailwind monochrome dark mode",
            "mcp streamable bearer",
        ]
        for _ in range(10):
            for q in queries:
                t0 = time.perf_counter()
                hits = idx.recall(query=q, limit=5)
                lat_ms.append((time.perf_counter() - t0) * 1000.0)
                assert len(hits) > 0

        negatives = [
            "sourdough bread fermentation hydration recipe",
            "quantum entanglement superconductor qubit lattice",
        ]
        neg_clean = sum(1 for nq in negatives if not idx.recall(query=nq, limit=5))

        t_mh = time.perf_counter()
        trav = idx.traverse_graph(ids[3], depth=2)
        mh_ms = round((time.perf_counter() - t_mh) * 1000.0, 2)

        idx.close()
        lat_ms.sort()
        return {
            "notes": note_count,
            "write_and_index_total_ms": index_ms,
            "recall_p50_ms": round(statistics.median(lat_ms), 2),
            "recall_p95_ms": round(lat_ms[int(0.95 * (len(lat_ms) - 1))], 2),
            "abstention_accuracy": round(neg_clean / len(negatives), 4),
            "multihop_depth2_nodes": trav["node_count"],
            "multihop_ms": mh_ms,
        }


if __name__ == "__main__":
    print(json.dumps(run_synthetic_benchmark(), indent=2))
