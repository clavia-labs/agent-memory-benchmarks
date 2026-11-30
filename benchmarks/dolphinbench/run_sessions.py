#!/usr/bin/env python3
"""Full resumable DolphinBench multi-session raw-log runner with official grading."""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

DOLPHIN_ROOT = Path(os.environ.get("DOLPHINBENCH_DIR", "datasets/dolphinbench"))
BENCH_REPO = Path(__file__).resolve().parents[2]
TARDIGRADE_ROOT = Path(os.environ.get("TARDIGRADE_DIR", str(BENCH_REPO / "vendor/tardigrade")))
BUN_RUNNER = BENCH_REPO / "benchmarks" / "dolphinbench" / "sessions.ts"

sys.path.insert(0, str(DOLPHIN_ROOT))
sys.path.insert(0, str(BENCH_REPO))

import yaml  # noqa: E402
from benchmarks.dolphinbench.grade import _patch_openai_reasoning_judge  # noqa: E402
from graders.mechanical import grade_tool_trace, load_tool_calls  # noqa: E402
from harness.adapter import Interaction  # noqa: E402
from harness.dataset import load_test  # noqa: E402
from harness.runner import Runner  # noqa: E402
from harness.submission import read_release  # noqa: E402

PERSONAS = ("alex", "morgan", "riley")


class _StubAdapter:
    def identity(self) -> dict:
        return {"harness": "tardigrade-multisession-raw-log"}

    def total_cost_usd(self, phase: str) -> float:
        return 0.0


def ingest_persona(persona: str, out_dir: Path) -> dict:
    persona_root = out_dir / "logs" / persona
    sessions_dir = persona_root / "sessions"
    index_path = persona_root / "index.sqlite"
    meta_path = persona_root / "ingest_summary.json"
    if meta_path.exists() and index_path.exists():
        return json.loads(meta_path.read_text(encoding="utf-8"))

    life_sim_path = DOLPHIN_ROOT / "registry" / "personas" / persona / "life_sim.yaml"
    life_sim = yaml.load(life_sim_path.read_text(encoding="utf-8"), Loader=yaml.CSafeLoader)
    records = []
    for idx, session in enumerate(life_sim["sessions"], 1):
        ts = str(session.get("narrative_date", ""))
        sid = str(session.get("id") or f"{persona}_s{idx:04d}")
        turns = [{"role": "user", "content": str(text)} for text in session.get("messages", [])]
        records.append({
            "sessionIndex": idx,
            "sessionId": sid,
            "date": ts,
            "turns": turns,
        })

    persona_root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
        json.dump(records, tmp)
        tmp_path = Path(tmp.name)
    try:
        proc = subprocess.run(
            [
                "bun", "run", str(BUN_RUNNER),
                "--ingest-json", str(tmp_path),
                "--sessions-dir", str(sessions_dir),
                "--index", str(index_path),
            ],
            cwd=TARDIGRADE_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        tmp_path.unlink(missing_ok=True)

    info = json.loads(proc.stdout.strip().splitlines()[-1])
    meta_path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info


def run_and_grade_one(
    runner: Runner,
    persona: str,
    test_path: Path,
    out_dir: Path,
    model: str,
    reasoning_effort: str,
) -> dict:
    spec = load_test(test_path)
    tid = str(spec.get("id") or test_path.stem).zfill(3)
    audit_path = out_dir / "audit" / f"{persona}_{tid}.json"
    grade_path = out_dir / "grades" / f"{persona}_{tid}.json"
    sessions_dir = out_dir / "logs" / persona / "sessions"
    index_path = out_dir / "logs" / persona / "index.sqlite"

    if not audit_path.exists():
        prompt = spec["test"]["prompt"] if isinstance(spec.get("test"), dict) else str(spec.get("test") or spec.get("prompt"))
        narrative_time = str(spec.get("narrative_anchor_date") or spec.get("narrative_time") or "")
        apps = runner._apps("tests", persona, tid, spec)
        req = Interaction(
            persona=persona,
            phase="tests",
            interaction_id=tid,
            message=prompt,
            narrative_time=narrative_time,
            apps=apps,
            work_dir=out_dir,
        )
        storage_dir = out_dir / "storage" / f"{persona}_{tid}"
        last_err: str | None = None
        for attempt in range(3):
            with tempfile.TemporaryDirectory(prefix="dolphin-ms-") as tmp:
                tmp_dir = Path(tmp)
                apps_path = tmp_dir / "apps.json"
                msg_path = tmp_dir / "message.txt"
                apps_path.write_text(json.dumps(apps), encoding="utf-8")
                msg_path.write_text(req.dated_message, encoding="utf-8")
                proc = subprocess.run(
                    [
                        "bun", "run", str(BUN_RUNNER),
                        "--sessions-dir", str(sessions_dir),
                        "--index", str(index_path),
                        "--apps-json", str(apps_path),
                        "--message-file", str(msg_path),
                        "--storage", str(storage_dir),
                        "--out", str(audit_path),
                        "--model", model,
                        "--reasoning-effort", reasoning_effort,
                        "--instance", f"{persona}-{tid}",
                    ],
                    cwd=TARDIGRADE_ROOT,
                    capture_output=True,
                    text=True,
                )
                if proc.returncode == 0 and audit_path.exists():
                    last_err = None
                    break
                last_err = (proc.stderr or proc.stdout)[-800:]
                time.sleep(2 ** attempt)
        if last_err is not None:
            return {"persona": persona, "tid": tid, "error": last_err, "passed": False}

    audit = json.loads(audit_path.read_text(encoding="utf-8"))

    if not grade_path.exists():
        calls_path = out_dir / "apps" / persona / tid / "calls.jsonl"
        calls = load_tool_calls(calls_path) if calls_path.exists() else []
        config = copy.deepcopy(spec["grade"]["config"])
        config["raise_on_judge_error"] = True
        grade = grade_tool_trace(calls, config, test_message=spec["test"])
        grade_path.parent.mkdir(parents=True, exist_ok=True)
        grade_path.write_text(json.dumps(grade, indent=2) + "\n", encoding="utf-8")
    else:
        grade = json.loads(grade_path.read_text(encoding="utf-8"))

    return {
        "persona": persona,
        "tid": tid,
        "passed": bool(grade.get("passed")),
        "totals": audit.get("totals", {}),
        "duration_ms": audit.get("duration_ms", 0),
    }


def main() -> None:
    _patch_openai_reasoning_judge()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--reasoning-effort", default="high")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--personas", nargs="+", default=list(PERSONAS), choices=PERSONAS)
    parser.add_argument("--limit-per-persona", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "grades").mkdir(parents=True, exist_ok=True)
    (args.out / "audit").mkdir(parents=True, exist_ok=True)

    release = read_release(DOLPHIN_ROOT)
    runner = Runner(release, args.out, _StubAdapter(), identity={"harness": "tardigrade-multisession"}, release_root=DOLPHIN_ROOT)

    checkpoints = {}
    for persona in args.personas:
        checkpoints[persona] = ingest_persona(persona, args.out)
        c = checkpoints[persona]
        print(f"[ingest] {persona}: {c['syncedSessions']} sessions, {c['syncedTurns']} msgs ({c['ingestMs']}ms + {c['syncMs']}ms sync)", flush=True)

    manifest = {
        "benchmark": "dolphinbench",
        "mode": "tardigrade_multisession_global_sync",
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "judge": {"backend": "openai", "model": "gpt-5.6-sol", "reasoning_effort": "medium"},
        "personas": args.personas,
        "limit_per_persona": args.limit_per_persona,
        "concurrency": args.concurrency,
        "checkpoints": checkpoints,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    results: list[dict] = []
    errors = 0
    for persona in args.personas:
        test_dir = DOLPHIN_ROOT / "tests" / persona
        test_files = sorted(test_dir.glob("[0-9][0-9][0-9].yaml"))
        if args.limit_per_persona is not None:
            test_files = test_files[: args.limit_per_persona]

        print(f"\n[{args.model} multisession | {persona}] {len(test_files)} tests (concurrency={args.concurrency})", flush=True)
        done = 0
        passed_persona = 0
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            futures = [
                pool.submit(run_and_grade_one, runner, persona, p, args.out, args.model, args.reasoning_effort)
                for p in test_files
            ]
            for fut in as_completed(futures):
                res = fut.result()
                results.append(res)
                done += 1
                if res.get("error"):
                    errors += 1
                elif res.get("passed"):
                    passed_persona += 1
                if done % 25 == 0 or done == len(test_files):
                    usd_so_far = sum(r.get("totals", {}).get("usd", 0.0) for r in results)
                    print(
                        f"  [{args.model} multisession | {persona}] {done}/{len(test_files)} done | "
                        f"passed={passed_persona}/{done} ({100.0 * passed_persona / done:.1f}%) | "
                        f"errors={errors} | cost=${usd_so_far:.2f}",
                        flush=True,
                    )

    total_tasks = len(results)
    total_passed = sum(1 for r in results if r.get("passed"))
    total_input = sum(r.get("totals", {}).get("input", 0) for r in results)
    total_cache_read = sum(r.get("totals", {}).get("cacheRead", 0) for r in results)
    total_output = sum(r.get("totals", {}).get("output", 0) for r in results)
    total_usd = sum(r.get("totals", {}).get("usd", 0.0) for r in results)
    by_persona = {}
    for persona in args.personas:
        pr = [r for r in results if r["persona"] == persona]
        pp = sum(1 for r in pr if r.get("passed"))
        by_persona[persona] = {
            "total": len(pr),
            "passed": pp,
            "accuracy": (pp / len(pr)) if pr else 0.0,
            "usd": sum(r.get("totals", {}).get("usd", 0.0) for r in pr),
        }

    summary = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "mode": "tardigrade_multisession_global_sync",
        "total": total_tasks,
        "passed": total_passed,
        "errors": errors,
        "accuracy": (total_passed / total_tasks) if total_tasks else 0.0,
        "total_cost_usd": total_usd,
        "ingestion_cost_usd": 0.0,
        "tokens": {
            "input": total_input,
            "cache_read": total_cache_read,
            "cache_hit_pct": (100.0 * total_cache_read / total_input) if total_input else 0.0,
            "output": total_output,
        },
        "by_persona": by_persona,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== DONE {args.model} multisession ({args.reasoning_effort}) ===\n"
        f"Score: {total_passed}/{total_tasks} ({summary['accuracy'] * 100:.1f}%) | "
        f"Cache hit: {summary['tokens']['cache_hit_pct']:.1f}% | "
        f"Total USD: ${total_usd:.2f} | Errors: {errors}",
        flush=True,
    )


if __name__ == "__main__":
    main()
