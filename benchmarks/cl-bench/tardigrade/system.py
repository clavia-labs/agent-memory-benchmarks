"""Tardigrade agent system: one agent harness with three memory modes.

memory="log" keeps every earlier question's raw interaction in the agent's durable event log and lets it read the log with SQL; memory="notes" gives it a persistent notes folder it maintains itself; memory="none" carries nothing over; memory="wiki" keeps the log and a wiki whose pages cite log events, rewritten by a consolidation pass after each question. Each question starts a fresh conversation in every mode, so the mode is the only difference. The agent runs in a Bun sidecar (tardigrade tools/clbench/server.ts).
"""

import atexit
import json
import os
import subprocess
import urllib.error
import urllib.request
from typing import Any, Optional

from ...interface import ContinualLearningSystem, Observation, Query, Response
from ...registry import register_system

DEFAULT_SIDECAR_DIR = os.environ.get("TARDIGRADE_CLBENCH_DIR", "/tmp/tardigrade-recall-spike/tools/clbench")
DEFAULT_MODEL_CONFIG = os.environ.get("TARDIGRADE_CLBENCH_MODEL_CONFIG", "/tmp/tardigrade-recall-spike/tools/lme-v2/models-61sol/wrangler.jsonc")


def _last_action(text: str) -> Optional[dict]:
    """Return the last JSON object in text that carries an action."""
    end = text.rfind("}")
    while end >= 0:
        start = text.rfind("{", 0, end)
        while start >= 0:
            try:
                value = json.loads(text[start : end + 1])
                if isinstance(value, dict) and "action" in value:
                    return value
            except ValueError:
                pass
            start = text.rfind("{", 0, start)
        end = text.rfind("}", 0, end)
    return None


@register_system("tardigrade")
class TardigradeSystem(ContinualLearningSystem):
    supports_baseline = False
    parallel_safe = True

    def __init__(self, memory: str = "log", model_config: str = DEFAULT_MODEL_CONFIG, effort: str = "medium", sidecar_dir: str = DEFAULT_SIDECAR_DIR, name: str | None = None):
        if memory not in ("log", "notes", "none", "wiki", "sqlwiki", "salience", "dream", "evidence", "reconcile", "fork"):
            raise ValueError("memory must be log, notes, none, wiki, sqlwiki, salience, dream, evidence, reconcile, or fork")
        self.memory, self.model_config, self.effort, self.sidecar_dir = memory, model_config, effort, sidecar_dir
        self._name = name or f"tardigrade_{memory}"
        self._process: subprocess.Popen | None = None
        self._port: int | None = None
        self._question: Optional[dict[str, Any]] = None
        self._turns: list[dict[str, Any]] = []
        self._consolidations: list[dict[str, Any]] = []
        atexit.register(self._stop)

    @property
    def name(self) -> str:
        return self._name

    def _start(self) -> None:
        self._stop()
        self._process = subprocess.Popen(["bun", "server.ts", "--mode", self.memory, "--config", self.model_config, "--effort", self.effort], cwd=self.sidecar_dir, stdout=subprocess.PIPE, text=True)
        line = self._process.stdout.readline()
        if not line:
            raise RuntimeError("tardigrade sidecar exited before reporting its port")
        self._port = json.loads(line)["port"]

    def _stop(self) -> None:
        if self._process is not None:
            self._process.terminate()
            try:
                self._process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None

    def _post(self, path: str, body: dict) -> dict:
        request = urllib.request.Request(f"http://127.0.0.1:{self._port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=3600) as response:
                payload = json.loads(response.read())
        except urllib.error.HTTPError as error:
            payload = json.loads(error.read() or b"{}") or {"error": f"HTTP {error.code}"}
        if "error" in payload:
            raise RuntimeError(f"tardigrade sidecar {path} failed: {payload['error']}")
        return payload

    def reset(self) -> None:
        self._start()
        self._question = None
        self._turns = []

    def respond(self, query: Query) -> Response:
        if self._process is None:
            self._start()
        question_id = str(query.instance_id)
        if self._question is None or self._question["question_id"] != question_id:
            self._question = {"question_id": question_id, "question_num": (query.instance_index or 0) + 1, "prompt": query.prompt, "steps": [], "answer": None, "db_path": (query.metadata or {}).get("db_path")}
            text = query.prompt
        else:
            last_line = query.prompt.strip().splitlines()[-1]
            text = f"{self._pending_result}\n\n{last_line}" if getattr(self, "_pending_result", None) else query.prompt
        self._pending_result = None
        reply = self._post("/turn", {"question_id": question_id, "text": text})
        action = reply.get("action") or _last_action(reply["text"]) or {"action": "ANSWER", "content": reply["text"].strip()[:500]}
        kind, content = str(action.get("action", "")).strip().upper(), str(action.get("content", ""))
        if kind == "QUERY":
            self._question["steps"].append({"sql": content, "result": ""})
        else:
            self._question["answer"] = content
        self._turns.append({"question_id": question_id, "action": kind, "model_calls": reply["modelCalls"], "tool_calls": reply["toolCalls"], "usage": reply["usage"]})
        return Response(action=query.response_schema(action=kind or "ANSWER", content=content), metadata={"tool_calls": reply["toolCalls"], "model_calls": reply["modelCalls"]})

    def observe(self, observation: Observation, next_query: Optional[Query] = None) -> None:
        if self._question is None:
            return
        if not observation.instance_complete:
            if self._question["steps"]:
                self._question["steps"][-1]["result"] = observation.content
            self._pending_result = observation.content
            return
        result = self._post("/episode", {**self._question, "feedback": observation.content})
        if result.get("consolidation"):
            self._consolidations.append({"question_id": self._question["question_id"], **result["consolidation"]})
        self._question = None

    def get_run_artifacts(self) -> Optional[dict[str, Any]]:
        return {"memory": self.memory, "turns": self._turns, "consolidations": self._consolidations}
