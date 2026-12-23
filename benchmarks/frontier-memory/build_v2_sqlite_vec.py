"""Build self-contained events_800_v2.sqlite with:
- events(session_id, step, role, text, peak_nll, valence)
- events_fts (FTS5 over text)
- events_vec (sqlite-vec vec0 float[1024] cosine over Qwen3-Embedding-0.6B)
"""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import numpy as np
import sqlite_vec

SRC_DB = "experiments/frontier-memory/out/corpus_v2_events/events_800_all50k.sqlite"
EMB_NPY = "experiments/frontier-memory/out/corpus_v2_events/qwen3_emb_all50k.npy"
OUT_DB = "experiments/frontier-memory/out/corpus_v2_events/events_800_v2.sqlite"


def main() -> None:
    t0 = time.monotonic()
    src = sqlite3.connect(SRC_DB)
    rows = src.execute(
        """
        SELECT session_id, step, role, text, peak_nll, app753, app963, rej190
        FROM events
        ORDER BY session_id, step
        """
    ).fetchall()
    src.close()

    emb = np.load(EMB_NPY).astype(np.float32)  # (N, 1024)
    assert len(rows) == emb.shape[0], f"Row mismatch: {len(rows)} vs {emb.shape[0]}"
    dim = int(emb.shape[1])

    out = Path(OUT_DB)
    if out.exists():
        out.unlink()

    dst = sqlite3.connect(str(out))
    dst.enable_load_extension(True)
    sqlite_vec.load(dst)
    dst.enable_load_extension(False)

    dst.execute("PRAGMA journal_mode=OFF")
    dst.execute("PRAGMA synchronous=OFF")
    dst.execute(
        """
        CREATE TABLE events (
            session_id TEXT NOT NULL,
            step INTEGER NOT NULL,
            role TEXT NOT NULL,
            text TEXT NOT NULL,
            peak_nll REAL,
            valence REAL,
            PRIMARY KEY (session_id, step)
        )
        """
    )
    dst.execute(
        """
        CREATE VIRTUAL TABLE events_fts USING fts5(
            text,
            content='events',
            content_rowid='rowid'
        )
        """
    )
    dst.execute(
        f"""
        CREATE VIRTUAL TABLE events_vec USING vec0(
            embedding float[{dim}] distance_metric=cosine
        )
        """
    )
    dst.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")

    # Filter out repeated harness boilerplate (role='system') while keeping exact emb alignment
    kept_indices = [i for i, r in enumerate(rows) if r[2] != "system"]
    kept_rows = [rows[i] for i in kept_indices]
    kept_emb = emb[kept_indices]

    # Insert events first so rowids 1..M match kept_emb[0..M-1]
    event_rows = []
    for sid, step, role, text, pn, a753, a963, r190 in kept_rows:
        val = float((a753 or 0.0) + (a963 or 0.0) - (r190 or 0.0))
        event_rows.append((sid, int(step), role, text or "", float(pn) if pn is not None else None, val))

    dst.executemany(
        "INSERT INTO events (session_id, step, role, text, peak_nll, valence) VALUES (?, ?, ?, ?, ?, ?)",
        event_rows,
    )
    dst.execute("INSERT INTO events_fts(events_fts) VALUES ('rebuild')")

    # Batch-insert vec0 rows with matching rowids 1..M
    vec_rows = [(i + 1, kept_emb[i].tobytes()) for i in range(len(kept_rows))]
    dst.executemany("INSERT INTO events_vec (rowid, embedding) VALUES (?, ?)", vec_rows)

    dst.execute("CREATE INDEX idx_events_role ON events(role)")
    dst.execute("CREATE INDEX idx_events_peak_nll ON events(peak_nll)")
    dst.execute("CREATE INDEX idx_events_valence ON events(valence)")

    dst.executemany(
        "INSERT INTO meta (key, value) VALUES (?, ?)",
        [
            ("embedding_model", "Qwen/Qwen3-Embedding-0.6B"),
            ("embedding_dim", str(dim)),
            ("distance_metric", "cosine"),
            ("valence_formula", "app753 + app963 - rej190"),
            ("surprise_model", "thinkingmachines/Inkling-2-Mini"),
            ("num_events", str(len(kept_rows))),
            ("excluded_roles", "system"),
        ],
    )
    dst.commit()
    dst.close()

    size_mb = out.stat().st_size / (1024 * 1024)
    print(f"Built {out} ({size_mb:.1f} MB, {len(kept_rows)}/{len(rows)} rows kept, dim={dim}) in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
