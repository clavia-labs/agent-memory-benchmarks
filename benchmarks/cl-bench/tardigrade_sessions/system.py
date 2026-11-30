"""Generic Tardigrade `sessions` system supporting all Continual Learning Bench tasks."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

from ...interface import ContinualLearningSystem, Observation, Query, Response
from ...registry import register_system
from ...usage import build_usage_event

SIDECAR_PATH = os.environ.get("TARDIGRADE_SIDECAR_PATH", str(Path(__file__).resolve().parent.parent / "sessions_sidecar.ts"))


def _last_json_object(text: str) -> Optional[dict[str, Any]]:
    """Extract the last valid JSON object from model output."""
    end = text.rfind("}")
    while end >= 0:
        start = text.rfind("{", 0, end)
        while start >= 0:
            try:
                value = json.loads(text[start : end + 1])
                if isinstance(value, dict):
                    return value
            except ValueError:
                pass
            start = text.rfind("{", 0, start)
        end = text.rfind("}", 0, end)
    return None


@register_system("tardigrade_sessions")
class TardigradeSessionsSystem(ContinualLearningSystem):
    """Runs the acting agent inside a Tardigrade Actor with `multiSessionLog` (`log`) or `multiSessionLog` + `wiki` (`log+wiki`)."""

    parallel_safe = True

    def __init__(
        self,
        model: str = "gpt-6-luna",
        effort: str = "medium",
        mode: str = "log",
        dream_model: str = "",
        system_prompt: str = "",
        name: str = "tardigrade_sessions",
    ):
        if mode not in ("log", "log+wiki"):
            raise ValueError(f"mode must be 'log' or 'log+wiki', got {mode!r}")
        self.model = model
        self.effort = effort
        self.mode = mode
        self.dream_model = dream_model or model
        self.system_prompt = system_prompt
        self._name = name if name != "tardigrade_sessions" or mode == "log" else f"tardigrade_{mode}"
        self._root: Path = Path(tempfile.mkdtemp(prefix="clb_tg_sessions_"))
        self._process: subprocess.Popen[str] | None = None
        self._port: int | None = None
        self._episode_count: int = 0
        self._current_instance_id: str | None = None
        self._raw_episode_messages: list[dict[str, str]] = []
        self._pending_observations: list[str] = []
        atexit.register(self._stop)

    @property
    def name(self) -> str:
        return self._name

    def _start(self) -> None:
        self._stop()
        cmd = [
            "bun",
            SIDECAR_PATH,
            "--root",
            str(self._root),
            "--mode",
            self.mode,
            "--model",
            self.model,
            "--dream-model",
            self.dream_model,
            "--effort",
            self.effort,
        ]
        if self.system_prompt:
            cmd.extend(["--system-prompt", self.system_prompt])
        self._process = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        line = self._process.stdout.readline() if self._process.stdout else ""
        if not line:
            raise RuntimeError("tardigrade sessions sidecar exited before reporting its port")
        self._port = int(json.loads(line)["port"])

    def _stop(self) -> None:
        if self._process is not None:
            if self._port is not None:
                try:
                    self._post("/stop", {})
                except Exception:
                    pass
            self._process.terminate()
            try:
                self._process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None
        self._port = None

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        if self._port is None:
            raise RuntimeError("tardigrade sessions sidecar not started")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self._port}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                payload = json.loads(resp.read())
        except urllib.error.HTTPError as err:
            payload = json.loads(err.read() or b"{}") or {"error": f"HTTP {err.code}"}
        if "error" in payload:
            raise RuntimeError(f"sidecar {path} failed: {payload['error']}")
        return payload

    def reset(self) -> None:
        self._stop()
        if self._root.exists():
            shutil.rmtree(self._root, ignore_errors=True)
        self._root = Path(tempfile.mkdtemp(prefix="clb_tg_sessions_"))
        self._episode_count = 0
        self._current_instance_id = None
        self._raw_episode_messages = []
        self._pending_observations = []
        self._start()

    def _record_calls(self, calls: list[dict[str, Any]], call_type: str = "respond", model_override: str | None = None) -> None:
        model_name = model_override or self.model
        provider = "anthropic" if model_name.startswith("anthropic/") else "openai"
        for c in calls:
            inp = c.get("input")
            out = c.get("output")
            tot = (inp + out) if (inp is not None and out is not None) else None
            ev = build_usage_event(
                call_type=call_type,
                model=model_name,
                provider=provider,
                input_tokens=inp,
                output_tokens=out,
                total_tokens=tot,
                cached_input_tokens=c.get("cacheRead"),
                cache_creation_input_tokens=c.get("cacheWrite"),
            )
            if ev.cost_usd is None and c.get("usd") is not None:
                ev.cost_usd = c.get("usd")
            self.record_usage_event(ev)

    def _validate_action(self, raw_text: str, response_schema: Any) -> Any:
        parsed = _last_json_object(raw_text)
        if parsed is None:
            return None
        try:
            return response_schema.model_validate(parsed)
        except Exception:
            return None

    def respond(self, query: Query) -> Response:
        if self._process is None:
            self._start()
        inst_id = str(query.instance_id)
        is_first_turn = self._current_instance_id != inst_id
        if is_first_turn:
            self._current_instance_id = inst_id
            self._raw_episode_messages = []
            self._pending_observations = []

        query_text = query.prompt if query.prompt else "(no content)"
        if self._pending_observations:
            obs_block = "\n\n".join(self._pending_observations)
            self._pending_observations = []
            turn_prompt = f"{obs_block}\n\n{query_text}"
        else:
            turn_prompt = query_text
        self._raw_episode_messages.append({"role": "user", "content": query_text})
        schema = query.response_schema.model_json_schema()

        raw_text = ""
        action = None
        for attempt in range(4):
            use_fresh = attempt >= 2
            req_id = inst_id if not use_fresh else f"{inst_id}_r{attempt}"
            if attempt == 0:
                req_prompt = turn_prompt
                req_first = is_first_turn
            elif not use_fresh:
                req_prompt = (
                    f"Your previous output was empty, truncated, or invalid JSON. Return ONLY one complete valid JSON object matching:\n{json.dumps(schema)}"
                )
                req_first = False
            else:
                # Replay prior episode turns onto a clean thread so an empty/truncated assistant turn never poisons recovery.
                prior_turns = self._raw_episode_messages[:-1]
                replay = "\n\n".join(f"[{m['role'].upper()}]: {m['content']}" for m in prior_turns)
                replay_prefix = f"Current episode transcript so far:\n{replay}\n\n" if replay else ""
                req_prompt = (
                    f"{replay_prefix}{turn_prompt}\n\n"
                    f"IMPORTANT: Emit ONLY one complete valid JSON object matching:\n{json.dumps(schema)}"
                )
                req_first = True

            try:
                res = self._post(
                    "/respond",
                    {
                        "instanceId": req_id,
                        "prompt": req_prompt,
                        "schema": schema,
                        "episodeCount": self._episode_count,
                        "isFirstTurn": req_first,
                    },
                )
            except Exception as err:
                raw_text = f"<sidecar error: {err}>"
                action = None
                continue

            self._record_calls(res.get("calls", []))
            raw_text = str(res.get("text", ""))
            action = self._validate_action(raw_text, query.response_schema)
            if action is not None:
                break

        if action is None:
            raise RuntimeError(f"Failed to parse JSON action from agent output: {raw_text[:300]}")

        assistant_record = action.model_dump_json()
        self._raw_episode_messages.append({"role": "assistant", "content": assistant_record})
        return Response(
            action=action,
            metadata={
                "system_type": f"tardigrade_{self.mode}",
                "model": self.model,
                "mode": self.mode,
                "episodes_persisted": self._episode_count,
            },
        )

    def observe(self, observation: Observation, next_query: Query | None = None) -> None:
        content = observation.content.strip()
        if content:
            self._raw_episode_messages.append({"role": "user", "content": f"FEEDBACK: {content}"})
            if not observation.instance_complete:
                self._pending_observations.append(content)
        if observation.instance_complete:
            if self._raw_episode_messages:
                self._episode_count += 1
                res = self._post(
                    "/add",
                    {
                        "episode": self._episode_count,
                        "turns": self._raw_episode_messages,
                        "skipDream": next_query is None,
                    },
                )
                self._record_calls(res.get("calls", []), call_type="observe", model_override=self.dream_model)
            self._current_instance_id = None
            self._raw_episode_messages = []
            self._pending_observations = []

    def get_run_artifacts(self) -> dict[str, Any]:
        return {
            "artifact_type": f"tardigrade_{self.mode}",
            "episodes_persisted": self._episode_count,
        }
