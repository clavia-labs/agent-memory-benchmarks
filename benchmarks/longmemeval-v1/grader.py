#!/usr/bin/env python3
"""Official LongMemEval V1 binary QA judge adapted from xiaowu0162/LongMemEval."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request
from pathlib import Path


def judge_prompt(question_type: str, question_id: str, question: str, answer: str, hypothesis: str) -> str:
    if question_id.endswith("_abs"):
        return (
            "I will give you an unanswerable question, an explanation, and a response from a model. "
            "Please answer yes if the model correctly identifies the question as unanswerable. "
            "The model could say that the information is incomplete, or some other information is given "
            "but the asked information is not.\n\n"
            f"Question: {question}\n\n"
            f"Explanation: {answer}\n\n"
            f"Model Response: {hypothesis}\n\n"
            "Does the model correctly identify the question as unanswerable? Answer yes or no only."
        )
    if question_type == "single-session-preference":
        return (
            "I will give you a question, a rubric for desired personalized response, and a response from a model. "
            "Please answer yes if the response satisfies the desired response. Otherwise, answer no. "
            "The model does not need to reflect all the points in the rubric. The response is correct as long as "
            "it recalls and utilizes the user's personal information correctly.\n\n"
            f"Question: {question}\n\n"
            f"Rubric: {answer}\n\n"
            f"Model Response: {hypothesis}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
    if question_type == "temporal-reasoning":
        return (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response is equivalent to the correct answer or contains all the intermediate steps "
            "to get the correct answer, you should also answer yes. If the response only contains a subset "
            "of the information required by the answer, answer no. In addition, do not penalize off-by-one "
            "errors for the number of days. If the question asks for the number of days/weeks/months, etc., "
            "and the model makes off-by-one errors (e.g., predicting 19 days when the answer is 18), the model's "
            "response is still correct.\n\n"
            f"Question: {question}\n\n"
            f"Correct Answer: {answer}\n\n"
            f"Model Response: {hypothesis}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
    if question_type == "knowledge-update":
        return (
            "I will give you a question, a correct answer, and a response from a model. "
            "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
            "If the response contains some previous information along with an updated answer, the response "
            "should be considered as correct as long as the updated answer is the required answer.\n\n"
            f"Question: {question}\n\n"
            f"Correct Answer: {answer}\n\n"
            f"Model Response: {hypothesis}\n\n"
            "Is the model response correct? Answer yes or no only."
        )
    return (
        "I will give you a question, a correct answer, and a response from a model. "
        "Please answer yes if the response contains the correct answer. Otherwise, answer no. "
        "If the response is equivalent to the correct answer or contains all the intermediate steps "
        "to get the correct answer, you should also answer yes. If the response only contains a subset "
        "of the information required by the answer, answer no.\n\n"
        f"Question: {question}\n\n"
        f"Correct Answer: {answer}\n\n"
        f"Model Response: {hypothesis}\n\n"
        "Is the model response correct? Answer yes or no only."
    )


def call_judge(prompt: str, model: str, base_url: str, api_key: str) -> tuple[str, dict]:
    body = json.dumps({
        "model": model,
        "temperature": 0,
        "max_tokens": 10,
        "messages": [{"role": "user", "content": prompt}],
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    text = payload["choices"][0]["message"]["content"].strip()
    return text, payload.get("usage", {})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--judge-model", default="openai/gpt-4o-2024-08-06")
    parser.add_argument("--base-url", default=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"))
    args = parser.parse_args()

    api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set OPENROUTER_API_KEY or OPENAI_API_KEY before running the grader.")

    runs_dir = args.run_dir / "runs"
    grades_dir = args.run_dir / "grades"
    grades_dir.mkdir(parents=True, exist_ok=True)

    total = 0
    correct = 0
    by_type: dict[str, dict[str, int]] = {}

    for path in sorted(runs_dir.glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        qid = record["question_id"]
        qtype = record["question_type"]
        prompt = judge_prompt(qtype, qid, record["question"], str(record["answer"]), record["hypothesis"])
        verdict_raw, usage = call_judge(prompt, args.judge_model, args.base_url, api_key)
        passed = verdict_raw.lower().startswith("yes")
        total += 1
        correct += int(passed)
        bucket = by_type.setdefault(qtype, {"passed": 0, "total": 0})
        bucket["total"] += 1
        bucket["passed"] += int(passed)
        grade_record = {
            "question_id": qid,
            "question_type": qtype,
            "judge_model": args.judge_model,
            "verdict_raw": verdict_raw,
            "passed": passed,
            "usage": usage,
        }
        (grades_dir / f"{qid}.json").write_text(json.dumps(grade_record, indent=2) + "\n", encoding="utf-8")
        print(f"{qid} [{qtype}]: {'PASS' if passed else 'FAIL'} ({verdict_raw})")

    summary = {
        "judge_model": args.judge_model,
        "total": total,
        "passed": correct,
        "accuracy": (correct / total) if total else 0.0,
        "by_type": {k: {**v, "accuracy": v["passed"] / v["total"]} for k, v in sorted(by_type.items())},
    }
    (args.run_dir / "grade_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nOverall: {correct}/{total} ({summary['accuracy'] * 100:.1f}%)")


if __name__ == "__main__":
    main()
