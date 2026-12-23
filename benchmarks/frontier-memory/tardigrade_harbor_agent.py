"""Harbor BaseAgent adapter that delegates task execution to the native Tardigrade solver.

Spawns `bun run experiments/frontier-memory/inceptor/tardigrade_dapt_solver.ts` against the
live Harbor Docker container with native `Agent.compact`, `bash`, and SQLite FTS5/SQL tools.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
from pathlib import Path
from typing import override

from harbor.agents.base import BaseAgent
try:
    from harbor.agents.base import AgentCapabilities
except ImportError:
    AgentCapabilities = None  # type: ignore[assignment]
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

DEFAULT_API_BASE = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Small"
DEFAULT_CONTEXT_WINDOW = 131_072
DEFAULT_OUTPUT_CHAR_LIMIT = 12_000
DEFAULT_INFERENCE_TIMEOUT_MS = 1_200_000
DEFAULT_LOG_TOOLS = "on"
DEFAULT_RECALL = "off"
DEFAULT_RECALL_K = 2
DEFAULT_SOLVER_SCRIPT = "experiments/frontier-memory/inceptor/tardigrade_fm_solver.ts"
DEFAULT_INDEX_FILE = "experiments/frontier-memory/out/corpus_surprise_policies/unified_index_800.txt"
DEFAULT_RAW_LOG_DB = "experiments/frontier-memory/out/corpus_surprise_policies/corpus_steps_800.sqlite"


class TardigradeHarborAgent(BaseAgent):
    """Harbor agent backed by the native Tardigrade Actor + Agent.compact runtime."""

    if AgentCapabilities is not None:
        capabilities = AgentCapabilities(mcp_servers=True, reasoning_effort=True, base_url=True)

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        api_base: str = DEFAULT_API_BASE,
        provider: str = "openai-compat",
        reasoning_effort: str = "",
        effort: str = "",
        auth_header: str = "",
        raw_log_db: str | None = DEFAULT_RAW_LOG_DB,
        index_file: str | None = DEFAULT_INDEX_FILE,
        context_window: int = DEFAULT_CONTEXT_WINDOW,
        max_tokens: int | None = None,
        compact_trigger_ratio: float | None = None,
        compact_retain_ratio: float | None = None,
        turn_id: str | None = None,
        max_resume_attempts: int | None = None,
        vec_server_url: str | None = None,
        auto_recall_k: int | None = None,
        recency_weight: float | None = None,
        enable_code_mode: bool = False,
        infer_model: str | None = None,
        infer_base_url: str | None = None,
        infer_auth_header: str | None = None,
        infer_provider_order: str | None = None,
        infer_reasoning_effort: str | None = None,
        infer_max_calls: int | None = None,
        infer_concurrency: int | None = None,
        code_output_char_limit: int | None = None,
        output_char_limit: int = DEFAULT_OUTPUT_CHAR_LIMIT,
        inference_timeout_ms: int = DEFAULT_INFERENCE_TIMEOUT_MS,
        solver_script: str = DEFAULT_SOLVER_SCRIPT,
        recall: str = DEFAULT_RECALL,
        log_tools: str = DEFAULT_LOG_TOOLS,
        recall_k: int = DEFAULT_RECALL_K,
        **kwargs,
    ) -> None:
        super().__init__(logs_dir=logs_dir, model_name=model_name, **kwargs)
        self.api_base = api_base
        self.provider = provider
        self.reasoning_effort = reasoning_effort or effort
        self.auth_header = auth_header
        self.raw_log_db = raw_log_db or ""
        self.index_file = index_file if index_file is not None else ""
        self.log_tools = log_tools
        self.recall = recall
        self.recall_k = int(recall_k)
        self.context_window = int(context_window)
        self.max_tokens = int(max_tokens) if max_tokens is not None else None
        self.compact_trigger_ratio = float(compact_trigger_ratio) if compact_trigger_ratio is not None else None
        self.compact_retain_ratio = float(compact_retain_ratio) if compact_retain_ratio is not None else None
        self.turn_id = turn_id
        self.max_resume_attempts = int(max_resume_attempts) if max_resume_attempts is not None else None
        self.vec_server_url = vec_server_url or ""
        self.auto_recall_k = int(auto_recall_k) if auto_recall_k is not None else None
        self.recency_weight = float(recency_weight) if recency_weight is not None else None
        self.enable_code_mode = bool(enable_code_mode)
        self.infer_model = infer_model
        self.infer_base_url = infer_base_url
        self.infer_auth_header = infer_auth_header
        self.infer_provider_order = infer_provider_order
        self.infer_reasoning_effort = infer_reasoning_effort
        self.infer_max_calls = int(infer_max_calls) if infer_max_calls is not None else None
        self.infer_concurrency = int(infer_concurrency) if infer_concurrency is not None else None
        self.code_output_char_limit = int(code_output_char_limit) if code_output_char_limit is not None else None
        self.output_char_limit = int(output_char_limit)
        self.inference_timeout_ms = int(inference_timeout_ms)
        self.solver_script = solver_script

    @staticmethod
    @override
    def name() -> str:
        return "tardigrade-native"

    @override
    def version(self) -> str | None:
        return "0.1.0"

    @override
    async def setup(self, environment: BaseEnvironment) -> None:
        return None

    @override
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        # Try local Docker container first; fall back to an ephemeral localhost HTTP -> environment.exec bridge
        # so remote Harbor environments (Modal, Daytona, E2B) work identically with local SQLite + embeddings.
        session_prefix = getattr(environment, "session_id", "").lower()
        container_id = ""
        try:
            ps_proc = await asyncio.create_subprocess_exec(
                "docker",
                "ps",
                "--format",
                "{{.ID}} {{.Names}}",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=os.environ.copy(),
            )
            ps_out, _ = await ps_proc.communicate()
            for line in ps_out.decode("utf-8", errors="replace").splitlines():
                parts = line.strip().split(None, 1)
                if len(parts) != 2:
                    continue
                cid, cname = parts
                if cname.endswith("-main-1") and (not session_prefix or session_prefix in cname.lower()):
                    container_id = cid
                    break
        except Exception:
            container_id = ""

        bridge_server: asyncio.AbstractServer | None = None
        exec_bridge_url = ""
        if not container_id:
            async def _handle_exec(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                try:
                    header_bytes = await reader.readuntil(b"\r\n\r\n")
                    headers_text = header_bytes.decode("utf-8", errors="replace")
                    content_length = 0
                    for hline in headers_text.split("\r\n")[1:]:
                        if hline.lower().startswith("content-length:"):
                            content_length = int(hline.split(":", 1)[1].strip())
                    body = await reader.readexactly(content_length) if content_length > 0 else b"{}"
                    req = json.loads(body.decode("utf-8"))
                    argv = [str(a) for a in (req.get("argv") or [])]
                    stdin_text = req.get("stdin")
                    timeout_sec = max(10, int((req.get("timeout_ms") or 180_000) / 1000))
                    shell_cmd = shlex.join(argv)
                    if stdin_text is not None:
                        b64 = base64.b64encode(str(stdin_text).encode("utf-8")).decode("ascii")
                        shell_cmd = f"printf '%s' {shlex.quote(b64)} | base64 -d | {shell_cmd}"
                    res = await environment.exec(command=shell_cmd, timeout_sec=timeout_sec)
                    resp_payload = json.dumps(
                        {
                            "out": res.stdout or "",
                            "err": res.stderr or "",
                            "code": int(res.return_code if res.return_code is not None else 0),
                        }
                    ).encode("utf-8")
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + str(len(resp_payload)).encode("ascii")
                        + b"\r\nConnection: close\r\n\r\n"
                        + resp_payload
                    )
                    await writer.drain()
                except Exception as exc:
                    err_payload = json.dumps({"out": "", "err": str(exc), "code": 1}).encode("utf-8")
                    writer.write(
                        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
                        + str(len(err_payload)).encode("ascii")
                        + b"\r\nConnection: close\r\n\r\n"
                        + err_payload
                    )
                    await writer.drain()
                finally:
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except Exception:
                        pass

            bridge_server = await asyncio.start_server(_handle_exec, "127.0.0.1", 0)
            port = bridge_server.sockets[0].getsockname()[1]
            exec_bridge_url = f"http://127.0.0.1:{port}/exec"

        inst_path = self.logs_dir / "instruction.txt"
        inst_path.write_text(instruction, encoding="utf-8")
        log_path = self.logs_dir / "tardigrade_solver.log"

        cmd = [
            "bun",
            "run",
            self.solver_script,
            "--instruction-file",
            str(inst_path),
            *(["--container", container_id] if container_id else ["--exec-bridge-url", exec_bridge_url]),
            "--provider",
            self.provider,
            "--base-url",
            self.api_base,
            "--model",
            self.model_name or DEFAULT_MODEL,
            "--context-window",
            str(self.context_window),
            "--output-char-limit",
            str(self.output_char_limit),
            "--inference-timeout-ms",
            str(self.inference_timeout_ms),
            "--out-dir",
            str(self.logs_dir),
        ]
        cmd.extend(["--log-tools", self.log_tools, "--recall", self.recall, "--recall-k", str(self.recall_k)])
        cmd.extend(["--db", self.raw_log_db, "--index-file", self.index_file])
        if self.reasoning_effort:
            cmd.extend(["--reasoning-effort", self.reasoning_effort])
        if self.auth_header:
            cmd.extend(["--auth-header", self.auth_header])
        if self.max_tokens is not None:
            cmd.extend(["--max-tokens", str(self.max_tokens)])
        if self.compact_trigger_ratio is not None:
            cmd.extend(["--compact-trigger-ratio", str(self.compact_trigger_ratio)])
        if self.compact_retain_ratio is not None:
            cmd.extend(["--compact-retain-ratio", str(self.compact_retain_ratio)])
        if self.turn_id:
            cmd.extend(["--turn-id", self.turn_id])
        if self.max_resume_attempts is not None:
            cmd.extend(["--max-resume-attempts", str(self.max_resume_attempts)])
        if self.vec_server_url:
            cmd.extend(["--vec-server-url", self.vec_server_url])
        if self.auto_recall_k is not None:
            cmd.extend(["--auto-recall-k", str(self.auto_recall_k)])
        if self.recency_weight is not None:
            cmd.extend(["--recency-weight", str(self.recency_weight)])
        if self.enable_code_mode:
            cmd.extend(["--enable-code-mode", "true"])
        if self.infer_model:
            cmd.extend(["--infer-model", self.infer_model])
        if self.infer_base_url:
            cmd.extend(["--infer-base-url", self.infer_base_url])
        if self.infer_auth_header:
            cmd.extend(["--infer-auth-header", self.infer_auth_header])
        if self.infer_provider_order is not None:
            cmd.extend(["--infer-provider-order", self.infer_provider_order])
        if self.infer_reasoning_effort is not None:
            cmd.extend(["--infer-reasoning-effort", self.infer_reasoning_effort])
        if self.infer_max_calls is not None:
            cmd.extend(["--infer-max-calls", str(self.infer_max_calls)])
        if self.infer_concurrency is not None:
            cmd.extend(["--infer-concurrency", str(self.infer_concurrency)])
        if self.code_output_char_limit is not None:
            cmd.extend(["--code-output-char-limit", str(self.code_output_char_limit)])
        mcp_list = [
            {"name": s.name, "transport": getattr(s, "transport", "streamable-http"), "url": getattr(s, "url", "")}
            for s in (getattr(self, "mcp_servers", None) or [])
            if getattr(s, "url", "")
        ]
        if mcp_list:
            cmd.extend(["--mcp-servers", json.dumps(mcp_list)])

        try:
            with log_path.open("a", encoding="utf-8") as log_f:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdout=log_f,
                    stderr=asyncio.subprocess.STDOUT,
                    env=os.environ.copy(),
                )
                rc = await proc.wait()
        finally:
            if bridge_server is not None:
                bridge_server.close()
                await bridge_server.wait_closed()

        result_path = self.logs_dir / "result.json"
        if result_path.exists():
            meta = json.loads(result_path.read_text(encoding="utf-8"))
            usage = meta.get("usage") or {}
            if usage:
                context.n_input_tokens = usage.get("input_tokens")
                context.n_cache_tokens = usage.get("cache_read_tokens")
                context.n_output_tokens = usage.get("output_tokens")
                context.cost_usd = usage.get("cost_usd")
            context.metadata = {
                "status": meta.get("status"),
                "steps": meta.get("steps"),
                "llm_calls": meta.get("llm_calls"),
                "elapsed_sec": meta.get("elapsed_sec"),
                "usage": usage,
                "return_code": rc,
            }
            traj = {
                "schema_version": "ATIF-v1.0",
                "session_id": session_prefix or "tardigrade",
                "agent": {"name": self.name(), "model_name": self.model_name or DEFAULT_MODEL},
                "steps": [
                    {"step_id": 1, "source": "user", "message": instruction},
                    {"step_id": 2, "source": "agent", "message": str(meta.get("output") or "")},
                ],
            }
            (self.logs_dir / "trajectory.json").write_text(json.dumps(traj, indent=2), encoding="utf-8")
        else:
            context.metadata = {"return_code": rc}
