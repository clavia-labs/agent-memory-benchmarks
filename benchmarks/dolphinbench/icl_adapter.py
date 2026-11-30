"""DolphinBench official Adapter backed by bare Tardigrade ICL (zero memory library)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from harness.adapter import Interaction, InteractionRecord

BUN_RUNNER = Path(__file__).resolve().parent / "icl.ts"
TARDIGRADE_ROOT = Path(os.environ.get("TARDIGRADE_DIR", str(Path(__file__).resolve().parents[2] / "vendor/tardigrade")))


def _git_head(path: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=path, text=True).strip()
    except Exception:
        return "unknown"


class TardigradeDolphinIclAdapter:
    def __init__(self, options: dict, work_dir: Path) -> None:
        self.options = dict(options or {})
        self.work_dir = Path(work_dir)
        self.model = str(self.options.get("model", "gpt-5.6-luna"))
        self.reasoning_effort = str(self.options.get("reasoning_effort", "high"))
        self.bun = str(self.options.get("bun", "bun"))
        self.history_dir = self.work_dir / "icl_history"
        self.audit_dir = self.work_dir / "icl_audit"

    def _history_path(self, persona: str) -> Path:
        return self.history_dir / f"{persona}.txt"

    def identity(self) -> dict:
        return {
            "harness": "tardigrade-icl-bare",
            "memory": "none (verbatim persona history in system prompt)",
            "provider": "openai",
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "tardigrade_sha": _git_head(TARDIGRADE_ROOT),
            "bench_repo_sha": _git_head(BUN_RUNNER.parents[2]),
        }

    def run_interaction(self, request: Interaction) -> InteractionRecord:
        if request.phase == "ingestion":
            self.history_dir.mkdir(parents=True, exist_ok=True)
            with self._history_path(request.persona).open("a", encoding="utf-8") as handle:
                handle.write(request.dated_message + "\n")
            return InteractionRecord(
                settings={"model": self.model, "mode": "icl_verbatim_append"},
                messages=[
                    {"role": "user", "content": request.dated_message},
                    {"role": "assistant", "content": "Recorded verbatim.", "usage": {"input_tokens": 0, "output_tokens": 0}},
                ],
                duration_ms=0.0,
            )

        history_path = self._history_path(request.persona)
        if not history_path.exists():
            raise FileNotFoundError(f"Missing ingested history for {request.persona}: {history_path}")

        self.audit_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.audit_dir / f"{request.persona}_{request.interaction_id}.json"
        storage_dir = self.audit_dir / "storage" / f"{request.persona}_{request.interaction_id}"

        with tempfile.TemporaryDirectory(prefix="dolphin-icl-") as tmp:
            tmp_dir = Path(tmp)
            apps_path = tmp_dir / "apps.json"
            msg_path = tmp_dir / "message.txt"
            apps_path.write_text(json.dumps(request.apps), encoding="utf-8")
            msg_path.write_text(request.dated_message, encoding="utf-8")

            proc = subprocess.run(
                [
                    self.bun, "run", str(BUN_RUNNER),
                    "--history", str(history_path),
                    "--apps-json", str(apps_path),
                    "--message-file", str(msg_path),
                    "--storage", str(storage_dir),
                    "--out", str(out_path),
                    "--model", self.model,
                    "--reasoning-effort", self.reasoning_effort,
                    "--instance", f"{request.persona}-{request.interaction_id}",
                ],
                cwd=TARDIGRADE_ROOT,
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"Tardigrade ICL failed ({proc.returncode}):\n{proc.stdout}\n{proc.stderr}")

        payload = json.loads(out_path.read_text(encoding="utf-8"))
        return InteractionRecord(
            settings={"model": self.model, "provider": "openai", "mode": "tardigrade_icl_bare"},
            messages=payload["messages"],
            duration_ms=payload["duration_ms"],
        )

    def freeze(self, persona: str) -> dict:
        path = self._history_path(persona)
        if not path.exists():
            raise FileNotFoundError(f"No history recorded for {persona}")
        raw = path.read_bytes()
        lines = raw.decode("utf-8").splitlines()
        return {
            "persona": persona,
            "messages": len(lines),
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }

    def verify_checkpoint(self, persona: str, checkpoint: dict) -> None:
        current = self.freeze(persona)
        if current != checkpoint:
            raise ValueError(f"History checkpoint mismatch for {persona}: {current} != {checkpoint}")

    def total_cost_usd(self, phase: Literal["ingestion", "tests"]) -> float:
        if phase == "ingestion":
            return 0.0
        if not self.audit_dir.exists():
            return 0.0
        total = 0.0
        for path in self.audit_dir.glob("*.json"):
            data = json.loads(path.read_text(encoding="utf-8"))
            total += float(data.get("totals", {}).get("usd", 0.0))
        return total


def make_adapter(options: dict, work_dir: Path) -> TardigradeDolphinIclAdapter:
    return TardigradeDolphinIclAdapter(options, work_dir)
