#!/usr/bin/env python3
"""Launcher for unmodified upstream xiaowu0162/LongMemEval-V2 with TardigradeMemory registered."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
LME_V2_DIR = Path(os.environ.get("LME_V2_DIR", str(REPO_ROOT / "vendor" / "LongMemEval-V2"))).resolve()

if not LME_V2_DIR.exists():
    sys.exit(
        f"Missing upstream LongMemEval-V2 at {LME_V2_DIR}. Run `bun run setup --upstream` or set LME_V2_DIR."
    )

sys.path.insert(0, str(LME_V2_DIR))
sys.path.insert(0, str(REPO_ROOT))

# Register TardigradeMemory with upstream memory_modules.memory.MEMORY_TYPES
_adapter_spec = importlib.util.spec_from_file_location(
    "tardigrade_lme_v2_adapter",
    Path(__file__).resolve().parent / "adapter.py",
)
assert _adapter_spec and _adapter_spec.loader
_adapter_mod = importlib.util.module_from_spec(_adapter_spec)
_adapter_spec.loader.exec_module(_adapter_mod)

# Wire "tardigrade" into upstream evaluation.harness runtime hooks without modifying upstream files
from evaluation import harness  # noqa: E402

harness.NONSHARED_PARALLEL_MEMORY_TYPES.add("tardigrade")

_orig_inject = harness.inject_runtime_memory_params


def _inject_with_tardigrade(
    memory_config,
    *,
    workspace_dir,
    trajectories_path,
    reader_temperature=None,
    reader_top_p=None,
    query_trace_dir=None,
):
    if memory_config.get("memory_type") == "tardigrade":
        runtime_config = {
            "memory_type": "tardigrade",
            "memory_params": dict(memory_config.get("memory_params", {})),
        }
        runtime_config["memory_params"]["workspace_dir"] = str(Path(workspace_dir).resolve())
        runtime_config["memory_params"]["trajectories_root_dir"] = str(Path(trajectories_path).resolve().parent)
        if query_trace_dir is not None:
            runtime_config["memory_params"]["query_trace_dir"] = str(Path(query_trace_dir).resolve())
        return runtime_config
    return _orig_inject(
        memory_config,
        workspace_dir=workspace_dir,
        trajectories_path=trajectories_path,
        reader_temperature=reader_temperature,
        reader_top_p=reader_top_p,
        query_trace_dir=query_trace_dir,
    )


harness.inject_runtime_memory_params = _inject_with_tardigrade


if __name__ == "__main__":
    harness.main()
