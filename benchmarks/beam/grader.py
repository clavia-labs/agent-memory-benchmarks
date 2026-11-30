#!/usr/bin/env python3
"""Official LLM-as-a-judge grader for BEAM-10M runs."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

AMB_RUBRIC_PROMPT = """Evaluate whether the following LLM response demonstrates compliance with the specified RUBRIC CRITERION.

QUESTION:
<question>

LLM RESPONSE:
<llm_response>

RUBRIC CRITERION:
<rubric_item>

SCORING GUIDELINES:

First, determine whether the rubric criterion is a POSITIVE requirement (the response SHOULD include something) or a NEGATIVE constraint (the response SHOULD NOT include something).

**For POSITIVE requirements** (response should contain, mention, or demonstrate something):
- **1.0 (Complete Compliance)**: The required element is present, accurate, and complete.
- **0.5 (Partial Compliance)**: The required element is partially present, has minor inaccuracies, or is incomplete.
- **0.0 (No Compliance)**: The required element is missing, incorrect, or the response is entirely off-topic / non-responsive.

**For NEGATIVE constraints** (response should NOT contain or should avoid something):
- **1.0**: The response is responsive AND the prohibited element is absent.
- **0.5**: The response is responsive but contains a borderline or ambiguous reference to the prohibited element.
- **0.0**: The prohibited element is present, OR the response is non-responsive.

**Compound statements** ("and"/commas joining multiple required elements): all present=1.0, some=0.5, none=0.0.

EVALUATION RULES:
1. Semantic tolerance: paraphrases and synonyms are acceptable.
2. Numeric/date equivalence: "$68,000"="68k"="sixty-eight thousand dollars"; "2 years"="24 months".
3. Case/punctuation/whitespace tolerance.
4. Hedging tolerance: do not penalize "I think"/"probably"/passive/verbosity if content satisfies the criterion.
5. Style neutrality: do not penalize tone/format/length unless the criterion requires it.
6. Responsiveness: completely off-topic or refusal = 0.0.
7. Independence: evaluate this criterion in isolation.
8. Specificity: vague generic answers score lower than specific, detailed ones.

Return JSON: {"score": <0.0 or 0.5 or 1.0>, "reason": "<one concise sentence>"}
"""

def call_judge(prompt: str, model: str, api_key: str) -> dict:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 300,
        "response_format": {"type": "json_object"},
    }).encode("utf-8")
    req = urllib.request.Request(
        "https://api.openai.com/v1/chat/completions",
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    content = data["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    raw = float(parsed.get("score", 0.0))
    clamped = 1.0 if raw >= 0.75 else (0.5 if raw >= 0.25 else 0.0)
    return {"score": clamped, "reason": parsed.get("reason", "")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--judge-model", default="gpt-4o-2024-08-06")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--grades-subdir", default="official_grades")
    parser.add_argument("--summary-file", default="official_grade_summary.json")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    api_key = os.environ["OPENAI_API_KEY"]
    runs_dir = args.run_dir / "runs"
    grades_dir = args.run_dir / args.grades_subdir
    grades_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(runs_dir.glob("*.json"))

    def load_question_lookup() -> dict[str, dict]:
        lookup: dict[str, dict] = {}
        exported = Path(os.environ.get("DATASETS_DIR", "datasets")) / "beam-10m" / "exported"
        if exported.exists():
            for cf in exported.glob("conv_*.json"):
                for q in json.loads(cf.read_text(encoding="utf-8")).get("questions", []):
                    lookup[q["qid"]] = q
        return lookup

    q_lookup = load_question_lookup()

    def grade_one(path: Path) -> dict:
        rec = json.loads(path.read_text(encoding="utf-8"))
        out = grades_dir / path.name
        if out.exists() and not args.force:
            return json.loads(out.read_text(encoding="utf-8"))
        raw_q = q_lookup.get(rec["qid"], {})
        ref = (
            rec.get("reference_answer")
            or rec.get("ideal_response")
            or raw_q.get("ideal_response")
            or raw_q.get("ideal_answer")
            or raw_q.get("ideal_summary")
            or raw_q.get("expected_compliance")
            or raw_q.get("answer")
            or ""
        )
        rubric = rec.get("rubric") or raw_q.get("rubric") or []
        if isinstance(rubric, str):
            rubric = [rubric] if rubric else []
        if rec.get("category") == "event_ordering":
            rubric = [r if "should" in str(r).lower() else f"LLM response should mention: {r}" for r in rubric]
        if not rubric and ref:
            rubric = [f"LLM response should contain: {ref}"]

        item_responses = []
        total_score = 0.0
        for item in rubric:
            prompt = (
                AMB_RUBRIC_PROMPT
                .replace("<question>", str(rec.get("question", "")))
                .replace("<rubric_item>", str(item))
                .replace("<llm_response>", rec["hypothesis"])
            )
            judged = call_judge(prompt, args.judge_model, api_key)
            total_score += judged["score"]
            item_responses.append(judged)

        q_score = (total_score / len(rubric)) if rubric else 0.0
        res = {
            "qid": rec["qid"],
            "category": rec["category"],
            "score": q_score,
            "passed": q_score >= 0.5,
            "rubric_count": len(rubric),
            "item_responses": item_responses,
        }
        out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    results = []
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        futs = [pool.submit(grade_one, p) for p in files]
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)

    by_cat = defaultdict(lambda: [0.0, 0])
    score_total = 0.0
    for r in results:
        by_cat[r["category"]][1] += 1
        by_cat[r["category"]][0] += r["score"]
        score_total += r["score"]

    summary = {
        "judge_model": args.judge_model,
        "protocol": "official_beam_rubric_mean",
        "total": len(results),
        "score_sum": score_total,
        "accuracy": (score_total / len(results)) if results else 0.0,
        "by_category": {
            k: {"score_sum": v[0], "total": v[1], "accuracy": v[0] / v[1]}
            for k, v in sorted(by_cat.items())
        },
    }
    (args.run_dir / args.summary_file).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Overall ({args.run_dir.name}): {score_total:.2f}/{len(results)} ({summary['accuracy']*100:.1f}%)", flush=True)
    for k, v in summary["by_category"].items():
        print(f"  {k}: {v['accuracy']*100:.1f}% ({v['score_sum']:.2f}/{v['total']})", flush=True)


if __name__ == "__main__":
    main()
