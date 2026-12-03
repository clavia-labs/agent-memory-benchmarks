import json
import subprocess
import threading
from pathlib import Path

try:
    from memory_modules.memory import register_memory, require
    from memory_modules.codex import CodexMemory
except ModuleNotFoundError:
    from benchmarks.longmemeval_v2.memory_modules.memory import register_memory, require
    from benchmarks.longmemeval_v2.memory_modules.codex import CodexMemory


@register_memory
class TardigradeMemory(CodexMemory):
    """Tardigrade log recall behind the Codex sandbox contract for LongMemEval V2.

    Insertion, span validation, and evidence rendering are inherited from CodexMemory, so the reader
    receives the same context format. Only the retrieval agent differs: each inserted trajectory is
    also recorded as events in a tardigrade thread journal, and each query runs a tardigrade agent that
    reads that journal through recall_describe and recall_sql, then writes memory_module_output.json.
    """

    memory_type = "tardigrade"

    def __init__(self, memory_params: dict[str, object]) -> None:
        params = dict(memory_params)
        tardigrade_params = dict(params.get("tardigrade_params", {}) or {})
        root = tardigrade_params.get("root") or str(Path(__file__).resolve().parent)
        require(isinstance(root, str) and root.strip(), "tardigrade_params.root must name the tardigrade checkout")
        bun = tardigrade_params.get("bun", "bun")
        codex_params = dict(params.get("codex_params", {}) or {})
        codex_params["binary"] = bun
        params["codex_params"] = codex_params
        super().__init__(params)
        self.memory_params = dict(memory_params)
        self.tardigrade_root = Path(root).expanduser().resolve()
        require((self.tardigrade_root / "tools/lme-v2/query.ts").exists(), f"missing tools/lme-v2/query.ts under {self.tardigrade_root}")
        self.tardigrade_policy = tardigrade_params.get("policy")
        self._ingest_lock = threading.Lock()
        self._ingested_count = -1

    def insert(self, trajectory: dict[str, object]) -> None:
        before = len(self.inserted_trajectory_ids)
        super().insert(trajectory)
        if len(self.inserted_trajectory_ids) == before:
            return None
        require(self.workspace_dir is not None, "tardigrade insert requires workspace_dir")
        with open(self.workspace_dir / "tardigrade_trajectories.jsonl", "a", encoding="utf-8") as handle:
            handle.write(json.dumps(trajectory, ensure_ascii=False) + "\n")
        return None

    def _base_journal(self) -> Path:
        require(self.workspace_dir is not None, "tardigrade query requires workspace_dir")
        base = self.workspace_dir / "tardigrade_base"
        with self._ingest_lock:
            if self._ingested_count != len(self.inserted_trajectory_ids):
                if base.exists():
                    subprocess.run(["rm", "-rf", str(base)], check=True)
                result = subprocess.run(
                    [str(self.codex_binary), "tools/lme-v2/ingest.ts", "--storage", str(base), "--trajectories", str(self.workspace_dir / "tardigrade_trajectories.jsonl")] + (["--policy", json.dumps(self.tardigrade_policy)] if self.tardigrade_policy else []),
                    cwd=self.tardigrade_root, capture_output=True, text=True,
                )
                (self.workspace_dir / "tardigrade_ingest.log").write_text(result.stdout + result.stderr, encoding="utf-8")
                require(result.returncode == 0, f"tardigrade ingest failed: {result.stderr[-2000:]}")
                self._ingested_count = len(self.inserted_trajectory_ids)
        return base

    def _build_codex_command(self, *, sandbox_dir: Path, last_message_path: Path) -> list[str]:
        command = [
            str(self.codex_binary), str(self.tardigrade_root / "tools/lme-v2/query.ts"),
            "--base", str(self._base_journal()),
            "--sandbox", str(sandbox_dir),
            "--out", str(last_message_path.parent / "tardigrade_report.json"),
            "--timeout", str(int(self.codex_timeout_seconds * 1000)),
        ]
        if self.tardigrade_policy:
            command.extend(["--policy", json.dumps(self.tardigrade_policy)])
        return command

    def _load_backend(self, input_dir: Path) -> None:
        super()._load_backend(input_dir)
        self._ingested_count = -1
