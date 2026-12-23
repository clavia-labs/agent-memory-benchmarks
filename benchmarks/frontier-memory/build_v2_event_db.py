"""Build single-table v2 event DB with per-event peak_nll, raw SwiGLU poles, and mean-centered L8 vectors.

Runs one local MLX forward pass of Inkling-2-Mini per non-boilerplate user event in `corpus_steps_800.sqlite`,
extracting both the 4 SwiGLU valence neuron activations (`app753`, `app963`, `rej190`, `bi115`) and the L8
residual vector (`2304` dims). Subtracts the global L8 mean vector ("cleaned L8 vector"), L2-normalizes,
joins per-event `peak_nll` from Tinker, and writes `out/corpus_v2_events/events_800.sqlite` + `l8_mean.npy`.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from pathlib import Path
from unittest.mock import patch

os.environ["HF_HUB_OFFLINE"] = "1"
import mlx.core as mx
import numpy as np
from mlx_vlm import load
from mlx_vlm.models import switch_layers
from mlx_vlm.models.inkling2 import language as ink

from exp_valence_neuron_scan import MODEL, read_neuron

BASE = Path(__file__).resolve().parent
SRC_DB = BASE / "out/corpus_surprise_policies/corpus_steps_800.sqlite"
TINKER_SURPRISE = BASE / "out/corpus_surprise_policies/tinker_surprise_events.jsonl"
OUT_DIR = BASE / "out/corpus_v2_events"
OUT_DB = OUT_DIR / "events_800.sqlite"
OUT_MEAN = OUT_DIR / "l8_mean.npy"

TARGET_LAYER = 8
POLES = [
    ("app753", 23, 84, 753, +1),
    ("app963", 23, 84, 963, -1),
    ("rej190", 32, 124, 190, +1),
    ("bi115", 29, 63, 115, -1),
]


def is_boilerplate(text: str) -> bool:
    s = (text or "").lstrip()
    return not s or s.startswith("<environment_context>") or s.startswith("# AGENTS.md")


def tap_neurons_and_l8(lm, ids: list[int], layer_idx: int = TARGET_LAYER) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single forward pass returning (routes, values, raw_l8_vec[D]) at the final token position."""
    indices, activations = [], []
    captured_l8: list[mx.array] = []
    gather, orig_swiglu = switch_layers._gather_sort, ink.SoftcappedSwiGLU.__call__
    target_layer_obj = lm.model.layers[layer_idx]
    layer_cls = type(target_layer_obj)
    orig_layer_call = layer_cls.__call__
    take = mx.array([len(ids) - 1])

    def observe(x, routes):
        result = gather(x, routes)
        indices.append((routes, result[2]))
        return result

    def tap_swiglu(layer, up, gate):
        y = orig_swiglu(layer, up, gate)
        routes, inverse = indices[len(activations)]
        selected = inverse.reshape(routes.shape)[0, take]

        def get(x):
            return x.reshape(-1, x.shape[-1])[selected]

        activations.append((routes[0, take], mx.where(get(gate) > 0, get(y), 0)))
        return y

    def tap_layer(self, *args, **kwargs):
        res = orig_layer_call(self, *args, **kwargs)
        if self is target_layer_obj:
            captured_l8.append(res[0, -1, :])
        return res

    with (
        patch.object(switch_layers, "_gather_sort", observe),
        patch.object(ink.SoftcappedSwiGLU, "__call__", tap_swiglu),
        patch.object(layer_cls, "__call__", tap_layer),
    ):
        lm.model(mx.array([ids], dtype=mx.int32))

    routes = mx.stack([x for x, _ in activations], axis=1)
    values = mx.stack([y for _, y in activations], axis=1)
    l8 = captured_l8[0]
    mx.eval(routes, values, l8)
    return (
        np.array(routes).astype(np.int16),
        np.array(values.astype(mx.float16)),
        np.array(l8.astype(mx.float32)),
    )


def load_peak_nll_map() -> dict[tuple[str, int], float]:
    """Load per-(session_id, step) peak_nll from Tinker forward-pass output and existing SQLite surprise_events."""
    out: dict[tuple[str, int], float] = {}
    if TINKER_SURPRISE.exists():
        for line in TINKER_SURPRISE.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = rec.get("session_id")
            for ev in (rec.get("selected_events") or rec.get("events") or []):
                st = ev.get("step")
                pn = ev.get("peakNll") if ev.get("peakNll") is not None else ev.get("peak_nll")
                if sid is not None and st is not None and pn is not None:
                    out[(str(sid), int(st))] = float(pn)
    if SRC_DB.exists():
        con = sqlite3.connect(str(SRC_DB))
        try:
            for sid, st, pn in con.execute("SELECT session_id, step, peak_nll FROM surprise_events"):
                if sid is not None and st is not None and pn is not None:
                    out.setdefault((str(sid), int(st)), float(pn))
        except Exception:
            pass
        con.close()
    return out


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    peak_nll_map = load_peak_nll_map()
    print(f"Loaded {len(peak_nll_map)} per-event peak_nll entries from Tinker.", flush=True)

    src = sqlite3.connect(str(SRC_DB))
    all_steps = src.execute(
        "SELECT session_id, step, role, text FROM steps ORDER BY session_id, step"
    ).fetchall()
    src.close()

    # Build previous-assistant context for every non-boilerplate user event
    targets: list[tuple[str, int, str, str]] = []
    last_asst_by_sid: dict[str, str] = {}
    for sid, step, role, text in all_steps:
        if role in ("assistant", "agent") and text and text.strip():
            last_asst_by_sid[sid] = text.strip()[-600:]
        elif role == "user" and not is_boilerplate(text):
            prev_a = last_asst_by_sid.get(sid, "")
            targets.append((sid, int(step), prev_a, text.strip()))

    print(f"Loading {MODEL} to score {len(targets)} user events (L{TARGET_LAYER} + 4 SwiGLU poles)...", flush=True)
    model, proc = load(str(MODEL))
    lm = model.language_model
    lm.freeze()
    lm.eval()
    enc = lambda s: proc.tokenizer.encode(s, add_special_tokens=False)

    scored_meta: dict[tuple[str, int], tuple[float, float, float, float]] = {}
    raw_vecs: list[np.ndarray] = []
    vec_keys: list[tuple[str, int]] = []

    t_score = time.monotonic()
    for idx, (sid, step, prev_a, utext) in enumerate(targets, 1):
        prompt = f"assistant: {prev_a}\nuser: {utext[:500]}\n" if prev_a else f"user: {utext[:500]}\n"
        ids = enc(prompt)
        if len(ids) > 512:
            ids = ids[-512:]
        r, v, l8 = tap_neurons_and_l8(lm, ids, TARGET_LAYER)
        s_map = {name: round(sgn * read_neuron(r, v, vis, exp, unit), 4) for name, vis, exp, unit, sgn in POLES}
        scored_meta[(sid, step)] = (s_map["app753"], s_map["app963"], s_map["rej190"], s_map["bi115"])
        raw_vecs.append(l8)
        vec_keys.append((sid, step))
        if idx % 250 == 0 or idx == len(targets):
            dt = time.monotonic() - t_score
            print(f"  [{idx}/{len(targets)}] {dt:.1f}s ({idx/dt:.1f} events/s)", flush=True)

    # Mean-center ("clean") and L2-normalize all L8 vectors, save global mean for query encoding
    mat = np.stack(raw_vecs, axis=0).astype(np.float32)
    mean_vec = mat.mean(axis=0)
    np.save(str(OUT_MEAN), mean_vec)
    centered = mat - mean_vec[None, :]
    norms = np.linalg.norm(centered, axis=1, keepdims=True) + 1e-8
    cleaned_fp16 = (centered / norms).astype(np.float16)
    vec_blobs: dict[tuple[str, int], bytes] = {
        key: cleaned_fp16[i].tobytes() for i, key in enumerate(vec_keys)
    }

    # Write clean single-table SQLite DB (`events` + `events_fts` + `meta`)
    if OUT_DB.exists():
        OUT_DB.unlink()
    dst = sqlite3.connect(str(OUT_DB))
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
            app753 REAL,
            app963 REAL,
            rej190 REAL,
            bi115 REAL,
            l8_vec BLOB,
            PRIMARY KEY (session_id, step)
        )
        """
    )
    dst.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    dst.executemany(
        "INSERT INTO meta (key, value) VALUES (?, ?)",
        [
            ("l8_layer", str(TARGET_LAYER)),
            ("l8_dim", str(mat.shape[1])),
            ("l8_dtype", "float16"),
            ("l8_mean_path", str(OUT_MEAN)),
            ("num_scored_user_events", str(len(vec_keys))),
        ],
    )

    batch = []
    for sid, step, role, text in all_steps:
        key = (sid, int(step))
        pn = peak_nll_map.get(key)
        poles = scored_meta.get(key)
        blob = vec_blobs.get(key)
        batch.append(
            (
                sid,
                int(step),
                role,
                text,
                pn,
                poles[0] if poles else None,
                poles[1] if poles else None,
                poles[2] if poles else None,
                poles[3] if poles else None,
                blob,
            )
        )
    dst.executemany(
        "INSERT INTO events VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        batch,
    )
    dst.execute(
        "CREATE VIRTUAL TABLE events_fts USING fts5(session_id UNINDEXED, step UNINDEXED, role UNINDEXED, text, content=events, content_rowid=rowid)"
    )
    dst.execute("INSERT INTO events_fts(events_fts) VALUES('rebuild')")
    dst.execute("CREATE INDEX idx_events_role_nll ON events(role, peak_nll)")
    dst.execute("CREATE INDEX idx_events_role_app ON events(role, app753)")
    dst.commit()
    dst.close()

    print(
        f"Built {OUT_DB} ({OUT_DB.stat().st_size / 1e6:.1f} MB) with {len(batch)} total events, "
        f"{len(vec_keys)} scored user events (L8 dim={mat.shape[1]}), in {time.monotonic() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
