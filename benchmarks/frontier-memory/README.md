# Frontier Memory (RLM vs Vanilla Direct Tools)

Reproducible Tardigrade agent setups, SQLite event log builders, and Harbor runner for [The bitter lesson for agent memory, part 2](https://hatchery.build/blog/generating-retrieval-algorithms-at-test-time).

## Files

- `tardigrade_fm_solver.ts`: Tardigrade solver supporting both arms on the same SQLite event log and matched coarse-to-fine workflow prompt:
  - **Vanilla (`--enable-code-mode=false`, default):** exposes `log_query(sql)`, `log_search(query, session_id?)`, and `log_vec_search(query, limit?, recency_weight?)`.
  - **RLM (`--enable-code-mode=true`):** exposes `execute` running a JavaScript REPL with `threads.query(sql)`, `infer.run(prompt, { schema? })`, and persistent `state`.
- `tardigrade_harbor_agent.py`: Harbor `BaseInstalledAgent` adapter driving `tardigrade_fm_solver.ts` inside Frontier Memory task containers.
- `build_v2_event_db.py`: Ingests the 800 Frontier Memory session transcripts (~46.5M tokens, 48,105 events) into SQLite (`events` + `events_fts`).
- `build_sessions_table.py`: Generates 2-3 sentence per-session summaries using `gpt-oss-120b` (`sessions` + `sessions_fts`).
- `build_v2_sqlite_vec.py`: Indexes `events` and `sessions` with 1024-dim cosine embeddings from `Qwen3-Embedding-0.6B` via `sqlite-vec` (`events_vec`, `sessions_vec`).

## Database schema

| Table | Schema / Index | Description |
| --- | --- | --- |
| `events` | `(session_id, step, role, text)` | Full uncompressed event log (48,105 events, ~46.5M tokens; `t0000`-`t0799` chronologically ordered) |
| `events_fts` | FTS5 on `events.text` | Full-text keyword search over events |
| `events_vec` | `sqlite-vec` (1024-dim cosine) | `Qwen3-Embedding-0.6B` vector search over events |
| `sessions` | `(session_id, num_steps, summary)` | High-level 2-3 sentence summaries per session (`gpt-oss-120b`) |
| `sessions_fts` | FTS5 on `sessions.summary` | Full-text keyword search over session summaries |
| `sessions_vec` | `sqlite-vec` (1024-dim cosine) | `Qwen3-Embedding-0.6B` vector search over session summaries |

## Results (Frontier Memory, 3 runs x 15 tasks = 45 trials per arm)

| Model (max effort) | Vanilla Pass@1 | RLM Pass@1 | Gain | Vanilla Pass@3 | RLM Pass@3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Hydrogen** | 55.6% (25/45) | 64.4% (29/45) | +8.9 pts | 60.0% | 73.3% |
| **Opus 5.5** | 55.6% (25/45) | 71.1% (32/45) | +15.6 pts | 73.3% | 86.7% |
| **Neon** | 68.9% (31/45) | 75.6% (34/45) | +6.7 pts | 80.0% | 80.0% |

## Running

1. Clone `clavia-labs/tardigrade` at `v0.61.0` (`4ec7e2f2` or newer on `main`) and point `vendor/tardigrade` to it (Part 1's `bun run setup` pins an older commit `593ca911`; Frontier Memory uses `v0.61.0+`).
2. Build the SQLite event log, session summaries, and `sqlite-vec` tables using `build_v2_event_db.py`, `build_sessions_table.py`, and `build_v2_sqlite_vec.py`.
3. Configure `MODEL_BASE_URL` and `MODEL_API_KEY` (plus `INFER_BASE_URL`, `INFER_API_KEY`, and `INFER_MODEL` for RLM sub-calls).
4. Run via Harbor pointing `--agent-import-path benchmarks.frontier-memory.tardigrade_harbor_agent:TardigradeHarborAgent` with `--ae enable_code_mode=false` (vanilla) or `--ae enable_code_mode=true` (RLM).
