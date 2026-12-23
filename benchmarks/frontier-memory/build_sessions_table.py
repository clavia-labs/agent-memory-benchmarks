"""Build session-level 2-3 sentence summaries and add sessions / sessions_fts / sessions_vec
tables to a copy of the v2 events SQLite database.

Uses OpenRouter (Cerebras openai/gpt-oss-120b by default) for fast parallel summarization
and the local Qwen3-Embedding-0.6B HTTP server for cosine embeddings.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

import httpx
import sqlite_vec

DEFAULT_SRC_DB = "experiments/frontier-memory/out/corpus_v2_events/events_800_v2.sqlite"
DEFAULT_OUT_DB = "experiments/frontier-memory/out/corpus_v2_events/events_800_v2_sessions.sqlite"
DEFAULT_SUMMARIES_JSONL = "experiments/frontier-memory/out/corpus_v2_events/session_summaries_779.jsonl"
DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_PROVIDER_ORDER = "Cerebras"
DEFAULT_CONCURRENCY = 16
DEFAULT_EMBED_URL = "http://127.0.0.1:8765/embed"
DEFAULT_MAX_DIGEST_CHARS = 8000
DEFAULT_EMBED_BATCH_SIZE = 32

SUMMARY_SYSTEM_PROMPT = (
    "You summarize a past agent session into 2 to 3 concise, information-dense factual sentences. "
    "Cover: (1) the core task, domain, repository, products, or entities involved; "
    "(2) any explicit user preferences, constraints, corrections, workflows, or rules expressed during the session; "
    "and (3) the final outcome (approved, rejected, or unresolved). "
    "Preserve exact identifiers, names, version tiers, metrics, and file or policy names when present. "
    "Output plain text only with no markdown bullets or headers."
)


def build_session_digest(
    session_id: str,
    rows: list[tuple[int, str, str, float | None, float | None]],
    max_chars: int,
) -> str:
    """Build a bounded digest prioritizing opening context, high-signal turns, and closing outcome."""
    n = len(rows)
    if n == 0:
        return f"Session {session_id}: (empty)"

    picked: set[int] = set()
    # Opening turns
    for i in range(min(4, n)):
        picked.add(i)
    # Closing turns
    for i in range(max(0, n - 4), n):
        picked.add(i)
    # All non-zero valence turns (approvals/rejections) and top peak_nll turns
    scored: list[tuple[float, int]] = []
    for i, (_step, role, _text, pn, val) in enumerate(rows):
        if val is not None and abs(val) > 0.01:
            picked.add(i)
        if pn is not None and role == "user":
            scored.append((pn, i))
    scored.sort(reverse=True)
    for _pn, i in scored[:6]:
        picked.add(i)

    ordered = sorted(picked)
    parts: list[str] = [f"Session {session_id} ({n} events):"]
    budget = max_chars - len(parts[0]) - 16
    per_item_cap = max(300, budget // max(1, len(ordered)))

    for idx in ordered:
        step, role, text, pn, val = rows[idx]
        clean = " ".join((text or "").split())
        if len(clean) > per_item_cap:
            clean = clean[: per_item_cap - 3] + "..."
        sig = []
        if pn is not None:
            sig.append(f"nll={pn:.2f}")
        if val is not None and abs(val) > 0.01:
            sig.append(f"val={val:+.2f}")
        sig_str = f" ({', '.join(sig)})" if sig else ""
        line = f"[step {step} {role}{sig_str}]: {clean}"
        if sum(len(p) + 1 for p in parts) + len(line) > max_chars:
            break
        parts.append(line)

    return "\n".join(parts)


async def summarize_one(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    api_key: str,
    model: str,
    provider_order: list[str],
    session_id: str,
    digest: str,
) -> tuple[str, str]:
    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
            {"role": "user", "content": digest},
        ],
        "temperature": 0.0,
        "max_tokens": 220,
        "reasoning": {"effort": "low"},
    }
    if provider_order:
        payload["provider"] = {"order": provider_order, "allow_fallbacks": True}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    async with sem:
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                resp = await client.post(
                    "https://openrouter.ai/api/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=45.0,
                )
                if resp.status_code in (429, 500, 502, 503, 504):
                    await asyncio.sleep(1.0 * (2**attempt))
                    continue
                resp.raise_for_status()
                data = resp.json()
                content = (data["choices"][0]["message"].get("content") or "").strip()
                content = " ".join(content.split())
                if content:
                    return session_id, content
            except Exception as exc:
                last_err = exc
                await asyncio.sleep(1.0 * (2**attempt))
        raise RuntimeError(f"Failed to summarize {session_id}: {last_err}")


async def generate_summaries(
    sessions_map: dict[str, list[tuple[int, str, str, float | None, float | None]]],
    cache_path: Path,
    model: str,
    provider_order: list[str],
    concurrency: int,
    max_digest_chars: int,
) -> dict[str, str]:
    summaries: dict[str, str] = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("session_id") and rec.get("summary"):
                summaries[rec["session_id"]] = rec["summary"]

    todo = [sid for sid in sorted(sessions_map.keys()) if sid not in summaries]
    print(f"[sessions] {len(summaries)} cached, {len(todo)} to summarize via {model} ({provider_order})")
    if not todo:
        return summaries

    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is required in environment")

    t0 = time.monotonic()
    sem = asyncio.Semaphore(concurrency)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    completed = 0

    async with httpx.AsyncClient() as client:
        tasks = [
            asyncio.create_task(
                summarize_one(
                    client,
                    sem,
                    api_key,
                    model,
                    provider_order,
                    sid,
                    build_session_digest(sid, sessions_map[sid], max_digest_chars),
                )
            )
            for sid in todo
        ]
        with cache_path.open("a") as out_f:
            for fut in asyncio.as_completed(tasks):
                sid, summary = await fut
                summaries[sid] = summary
                out_f.write(json.dumps({"session_id": sid, "summary": summary}) + "\n")
                out_f.flush()
                completed += 1
                if completed % 100 == 0 or completed == len(todo):
                    dt = time.monotonic() - t0
                    print(f"[sessions] summarized {completed}/{len(todo)} in {dt:.1f}s")

    return summaries


def embed_texts(texts: list[str], embed_url: str, batch_size: int) -> tuple[int, list[bytes]]:
    all_vecs: list[bytes] = []
    dim = 0
    t0 = time.monotonic()
    with httpx.Client(timeout=120.0) as client:
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = client.post(embed_url, json={"texts": batch})
            resp.raise_for_status()
            data = resp.json()
            dim = int(data["dim"])
            for b64 in data["embeddings_b64"]:
                all_vecs.append(base64.b64decode(b64))
    print(f"[sessions] embedded {len(all_vecs)} summaries (dim={dim}) in {time.monotonic() - t0:.1f}s")
    return dim, all_vecs


def main() -> None:
    parser = argparse.ArgumentParser(description="Add sessions summary/FTS/vec tables to v2 events SQLite DB.")
    parser.add_argument("--src-db", default=DEFAULT_SRC_DB)
    parser.add_argument("--out-db", default=DEFAULT_OUT_DB)
    parser.add_argument("--summaries-jsonl", default=DEFAULT_SUMMARIES_JSONL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--provider-order", default=DEFAULT_PROVIDER_ORDER)
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    parser.add_argument("--embed-url", default=DEFAULT_EMBED_URL)
    parser.add_argument("--embed-batch-size", type=int, default=DEFAULT_EMBED_BATCH_SIZE)
    parser.add_argument("--max-digest-chars", type=int, default=DEFAULT_MAX_DIGEST_CHARS)
    args = parser.parse_args()

    t0 = time.monotonic()
    src = sqlite3.connect(args.src_db)
    cols = {r[1] for r in src.execute("PRAGMA table_info(events)").fetchall()}
    has_signals = "peak_nll" in cols and "valence" in cols

    if has_signals:
        raw_rows = src.execute(
            "SELECT session_id, step, role, text, peak_nll, valence FROM events ORDER BY session_id, step"
        ).fetchall()
    else:
        raw_rows = [
            (sid, step, role, text, None, None)
            for sid, step, role, text in src.execute(
                "SELECT session_id, step, role, text FROM events ORDER BY session_id, step"
            ).fetchall()
        ]
    src.close()

    sessions_map: dict[str, list[tuple[int, str, str, float | None, float | None]]] = {}
    for sid, step, role, text, pn, val in raw_rows:
        sessions_map.setdefault(sid, []).append((int(step), role, text or "", pn, val))

    provider_order = [p.strip() for p in args.provider_order.split(",") if p.strip()]
    summaries = asyncio.run(
        generate_summaries(
            sessions_map=sessions_map,
            cache_path=Path(args.summaries_jsonl),
            model=args.model,
            provider_order=provider_order,
            concurrency=args.concurrency,
            max_digest_chars=args.max_digest_chars,
        )
    )

    ordered_sids = sorted(sessions_map.keys())
    summary_texts = [summaries[sid] for sid in ordered_sids]
    dim, vec_blobs = embed_texts(summary_texts, args.embed_url, args.embed_batch_size)

    out_path = Path(args.out_db)
    if out_path.exists():
        out_path.unlink()
    print(f"[sessions] copying {args.src_db} -> {args.out_db} ...")
    shutil.copy2(args.src_db, args.out_db)

    dst = sqlite3.connect(str(out_path))
    dst.enable_load_extension(True)
    sqlite_vec.load(dst)
    dst.enable_load_extension(False)

    dst.execute("PRAGMA journal_mode=OFF")
    dst.execute("PRAGMA synchronous=OFF")

    if has_signals:
        dst.execute(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                num_steps INTEGER NOT NULL,
                summary TEXT NOT NULL,
                max_peak_nll REAL,
                net_valence REAL
            )
            """
        )
    else:
        dst.execute(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                num_steps INTEGER NOT NULL,
                summary TEXT NOT NULL
            )
            """
        )

    dst.execute(
        """
        CREATE VIRTUAL TABLE sessions_fts USING fts5(
            summary,
            content='sessions',
            content_rowid='rowid'
        )
        """
    )
    dst.execute(
        f"""
        CREATE VIRTUAL TABLE sessions_vec USING vec0(
            embedding float[{dim}] distance_metric=cosine
        )
        """
    )

    session_records = []
    for sid in ordered_sids:
        ev = sessions_map[sid]
        num_steps = len(ev)
        summ = summaries[sid]
        if has_signals:
            nlls = [r[3] for r in ev if r[3] is not None]
            vals = [r[4] for r in ev if r[4] is not None]
            max_nll = max(nlls) if nlls else None
            net_val = sum(vals) if vals else 0.0
            session_records.append((sid, num_steps, summ, max_nll, net_val))
        else:
            session_records.append((sid, num_steps, summ))

    if has_signals:
        dst.executemany(
            "INSERT INTO sessions(session_id, num_steps, summary, max_peak_nll, net_valence) VALUES (?, ?, ?, ?, ?)",
            session_records,
        )
    else:
        dst.executemany(
            "INSERT INTO sessions(session_id, num_steps, summary) VALUES (?, ?, ?)",
            session_records,
        )

    dst.execute("INSERT INTO sessions_fts(sessions_fts) VALUES('rebuild')")
    dst.executemany(
        "INSERT INTO sessions_vec(rowid, embedding) VALUES (?, ?)",
        [(idx + 1, blob) for idx, blob in enumerate(vec_blobs)],
    )
    dst.execute("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)")
    dst.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('sessions_summary_model', ?)", (args.model,))
    dst.execute("INSERT OR REPLACE INTO meta(key, value) VALUES ('sessions_count', ?)", (str(len(ordered_sids)),))
    dst.commit()
    dst.close()

    total_chars = sum(len(s) for s in summary_texts)
    avg_chars = total_chars / max(1, len(summary_texts))
    print(
        f"[sessions] DONE in {time.monotonic() - t0:.1f}s: {out_path} "
        f"({out_path.stat().st_size / 1e6:.1f} MB) | "
        f"{len(ordered_sids)} sessions, avg {avg_chars:.0f} chars (~{total_chars // 4} tokens total)"
    )


if __name__ == "__main__":
    main()
