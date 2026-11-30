#!/usr/bin/env python3
"""Full resumable DolphinBench ICL runner with tool_config cache grouping and official grading."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

DOLPHIN_ROOT = Path(os.environ.get("DOLPHINBENCH_DIR", "datasets/dolphinbench"))
BENCH_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DOLPHIN_ROOT))
sys.path.insert(0, str(BENCH_REPO))

import yaml  # noqa: E402
from benchmarks.dolphinbench.grade import _patch_openai_reasoning_judge  # noqa: E402
from graders.mechanical import grade_tool_trace, load_tool_calls  # noqa: E402
from harness.adapter import Interaction  # noqa: E402
from harness.dataset import load_test  # noqa: E402
from harness.runner import Runner  # noqa: E402
from harness.submission import read_release  # noqa: E402
from benchmarks.dolphinbench.icl_adapter import TardigradeDolphinIclAdapter  # noqa: E402

PERSONAS = ("alex", "morgan", "riley")


def ingest_persona(adapter: TardigradeDolphinIclAdapter, persona: str, out_dir: Path) -> dict:
    hist_path = adapter._history_path(persona)
    if not hist_path.exists():
        life_sim_path = DOLPHIN_ROOT / "registry" / "personas" / persona / "life_sim.yaml"
        life_sim = yaml.load(life_sim_path.read_text(encoding="utf-8"), Loader=yaml.CSafeLoader)
        msg_idx = 0
        for session in life_sim["sessions"]:
            ts = str(session.get("narrative_date", ""))
            for text in session.get("messages", []):
                msg_idx += 1
                adapter.run_interaction(Interaction(
                    persona=persona, phase="ingestion", interaction_id=f"msg-{msg_idx:05d}",
                    message=str(text), narrative_time=ts, apps={}, work_dir=out_dir,
                ))
    return adapter.freeze(persona)


def run_and_grade_one(
    adapter: TardigradeDolphinIclAdapter,
    runner: Runner,
    persona: str,
    test_path: Path,
    out_dir: Path,
) -> dict:
    spec = load_test(test_path)
    tid = str(spec.get("id") or test_path.stem).zfill(3)
    audit_path = adapter.audit_dir / f"{persona}_{tid}.json"
    grade_path = out_dir / "grades" / f"{persona}_{tid}.json"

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
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                adapter.run_interaction(req)
                last_err = None
                break
            except Exception as exc:
                last_err = exc
                time.sleep(2 ** attempt)
        if last_err is not None:
            return {"persona": persona, "tid": tid, "error": str(last_err), "passed": False}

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
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--personas", nargs="+", default=list(PERSONAS), choices=PERSONAS)
    parser.add_argument("--limit-per-persona", type=int, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "grades").mkdir(parents=True, exist_ok=True)

    adapter = TardigradeDolphinIclAdapter(
        {"model": args.model, "reasoning_effort": args.reasoning_effort},
        args.out,
    )
    release = read_release(DOLPHIN_ROOT)
    runner = Runner(release, args.out, adapter, identity=adapter.identity(), release_root=DOLPHIN_ROOT)

    checkpoints: dict[str, dict] = {}
    for persona in args.personas:
        checkpoints[persona] = ingest_persona(adapter, persona, args.out)
        print(f"[ingest] {persona}: {checkpoints[persona]['messages']} msgs, {checkpoints[persona]['bytes']:,} bytes", flush=True)

    manifest = {
        "benchmark": "dolphinbench",
        "mode": "tardigrade_icl_bare",
        "identity": adapter.identity(),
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

        # Group by identical repair_server tool_config so consecutive tests share the OpenAI prompt cache prefix.
        runtime_tests = release.get(persona, {}).get("runtime", {}).get("tests", {})
        groups: dict[str, list[Path]] = defaultdict(list)
        for p in test_files:
            tid = p.stem.zfill(3)
            tc = runtime_tests.get(tid, {}).get("tool_config")
            key = json.dumps(tc, sort_keys=True) if tc is not None else "default"
            groups[key].append(p)

        ordered_groups = sorted(groups.values(), key=len, reverse=True)
        print(f"\n[{args.model} | {persona}] {len(test_files)} tests across {len(ordered_groups)} tool_config groups", flush=True)

        done = 0
        passed_persona = 0
        for g_idx, group in enumerate(ordered_groups, 1):
            # Warm cache with the first test in the group sequentially, then fan out the rest.
            first = run_and_grade_one(adapter, runner, persona, group[0], args.out)
            results.append(first)
            done += 1
            if first.get("error"):
                errors += 1
            elif first.get("passed"):
                passed_persona += 1

            rest = group[1:]
            if rest:
                with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    futures = [pool.submit(run_and_grade_one, adapter, runner, persona, p, args.out) for p in rest]
                    for fut in as_completed(futures):
                        res = fut.result()
                        results.append(res)
                        done += 1
                        if res.get("error"):
                            errors += 1
                        elif res.get("passed"):
                            passed_persona += 1
            if done % 20 == 0 or g_idx == len(ordered_groups):
                cost_so_far = adapter.total_cost_usd("tests")
                print(
                    f"  [{args.model} | {persona}] {done}/{len(test_files)} done | "
                    f"passed={passed_persona}/{done} ({100.0 * passed_persona / done:.1f}%) | "
                    f"errors={errors} | cost=${cost_so_far:.2f}",
                    flush=True,
                )

    total_tasks = len(results)
    total_passed = sum(1 for r in results if r.get("passed"))
    total_input = sum(r.get("totals", {}).get("input", 0) for r in results)
    total_cache_read = sum(r.get("totals", {}).get("cacheRead", 0) for r in results)
    total_output = sum(r.get("totals", {}).get("output", 0) for r in results)
    total_usd = adapter.total_cost_usd("tests")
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
        f"\n=== DONE {args.model} ({args.reasoning_effort}) ===\n"
        f"Score: {total_passed}/{total_tasks} ({summary['accuracy'] * 100:.1f}%) | "
        f"Cache hit: {summary['tokens']['cache_hit_pct']:.1f}% | "
        f"Total USD: ${total_usd:.2f} | Errors: {errors}",
        flush=True,
    )


if __name__ == "__main__":
    main()
