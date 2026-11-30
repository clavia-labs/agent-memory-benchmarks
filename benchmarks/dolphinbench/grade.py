#!/usr/bin/env python3
"""Grade DolphinBench ICL pilot runs with DolphinBench's official mechanical + semantic grader."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

DOLPHIN_ROOT = Path(os.environ.get("DOLPHINBENCH_DIR", "datasets/dolphinbench"))
BENCH_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(DOLPHIN_ROOT))

from graders import llm_judge  # noqa: E402
from graders.mechanical import grade_tool_trace, load_tool_calls  # noqa: E402
from harness.dataset import load_test  # noqa: E402


def _patch_openai_reasoning_judge() -> None:
    """Send max_completion_tokens + reasoning_effort=medium for gpt-5/gpt-6 models on direct OpenAI."""
    import os
    import time
    import urllib.request

    def _call_openai_reasoning(system_prompt: str, user_prompt: str, config: dict, timeout: int = 120) -> dict:
        model = config.get("judge_model", llm_judge.OPENAI_DEFAULT_MODEL)
        endpoint = config.get("judge_endpoint", llm_judge.OPENAI_DEFAULT_ENDPOINT)
        api_key = os.environ.get(config.get("judge_key_env", llm_judge.OPENAI_API_KEY_ENV), "")
        if not api_key:
            raise RuntimeError("Missing judge API key")
        is_reasoning = any(k in model for k in ("gpt-5", "gpt-6", "o1", "o3", "o4"))
        body: dict = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
        }
        if is_reasoning:
            body["max_completion_tokens"] = llm_judge.DEFAULT_MAX_TOKENS
            body["reasoning_effort"] = "medium"
        else:
            body["temperature"] = 0.0
            body["max_tokens"] = llm_judge.DEFAULT_MAX_TOKENS
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            method="POST",
        )
        started = time.monotonic()
        raw = llm_judge._urlopen_json(req, timeout, model=model)
        from graders.judge_recording import record_response
        record_response({k: v for k, v in body.items() if k != "messages"}, body["messages"], raw, (time.monotonic() - started) * 1000)
        return llm_judge._extract_json(raw["choices"][0]["message"]["content"])

    llm_judge._call_openai = _call_openai_reasoning


def main() -> None:
    _patch_openai_reasoning_judge()
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=BENCH_REPO / "runs/dolphinbench_icl_pilot_20261124")
    args = parser.parse_args()

    audit_dir = args.run_dir / "icl_audit"
    grades_dir = args.run_dir / "grades"
    grades_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    passed = 0
    for path in sorted(audit_dir.glob("*.json")):
        persona, tid = path.stem.split("_", 1)
        spec = load_test(DOLPHIN_ROOT / "tests" / persona / f"{tid}.yaml")
        calls_path = args.run_dir / "apps" / persona / tid / "calls.jsonl"
        calls = load_tool_calls(calls_path) if calls_path.exists() else []
        config = copy.deepcopy(spec["grade"]["config"])
        config["raise_on_judge_error"] = True
        result = grade_tool_trace(calls, config, test_message=spec["test"])
        ok = bool(result.get("passed"))
        total += 1
        passed += int(ok)
        (grades_dir / f"{persona}_{tid}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(f"{persona}/{tid}: {'PASS' if ok else 'FAIL'} (checks={result.get('passed_checks')}/{result.get('total_checks')})")
        if not ok:
            for d in result.get("details", []):
                if not d.get("ok", True):
                    print("  FAILED CHECK:", d)

    summary = {"total": total, "passed": passed, "accuracy": (passed / total) if total else 0.0}
    (args.run_dir / "grade_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nOverall: {passed}/{total} ({summary['accuracy'] * 100:.1f}%)")


if __name__ == "__main__":
    main()
