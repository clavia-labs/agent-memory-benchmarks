# Agent Memory Benchmarks

Reproducible Tardigrade agent setups, custom `sessions` library, and benchmark runners for **The bitter lesson for agent memory**.

## Setup

Requires [Bun](https://bun.sh) (`>=1.4.0`) and Python 3.11+ (for upstream benchmark graders and harnesses).

```sh
bun run setup
bun run smoke   # runs offline mock end-to-end tests across benchmarks
```

`bun run setup` wires `@clavia/tardigrade-*` dependencies from `TARDIGRADE_DIR`, a sibling `../tardigrade` checkout, or a fresh clone into `vendor/tardigrade`. Pass `--upstream` to also clone the upstream LongMemEval V2 and Continual Learning Bench Python harnesses into `vendor/`.

Set provider keys in your shell before running evaluations:

```sh
export OPENAI_API_KEY=...
export OPENROUTER_API_KEY=...   # required for LongMemEval V2 Qwen3.5-9B reader
export DATASETS_DIR=/path/to/datasets
```

## Layout

```text
├── lib/
│   └── sessions.ts            # Multi-session SQLite/FTS5 library (sessions_list, sessions_search, sessions_read, sessions_query)
├── scripts/
│   ├── setup.ts               # Links Tardigrade workspace packages and optional upstream harnesses
│   └── run-dolphinbench.ts    # Auto-detects DolphinBench .venv Python before invoking wrappers
└── benchmarks/
    ├── dolphinbench/          # Tardigrade log, sessions, and ICL runners + official grader
    ├── longmemeval-v1/        # LongMemEval V1 (S and M) sessions, log, and ICL runners + grader
    ├── longmemeval-v2/        # LongMemEval V2 Small Vision ingest/query tools + Python harness adapter
    ├── beam/                  # BEAM (100K, 500K, 1M, 10M) log and ICL runners + official grader
    └── cl-bench/              # Continual Learning Bench sidecar + raw-log and dreaming adapters
```

## Running benchmarks

Each benchmark runs through `bun run`. Use `--limit` / `--limit-per-persona` / `--q-limit` for quick smoke runs.

### DolphinBench

```sh
DOLPHINBENCH_DIR=$DATASETS_DIR/dolphinbench bun run eval:dolphinbench:log -- --model gpt-5.6-luna --reasoning-effort high --out runs/dolphinbench-log
DOLPHINBENCH_DIR=$DATASETS_DIR/dolphinbench bun run eval:dolphinbench:sessions -- --model gpt-6.1-sol --reasoning-effort high --out runs/dolphinbench-sessions
DOLPHINBENCH_DIR=$DATASETS_DIR/dolphinbench bun run eval:dolphinbench:icl -- --model gpt-6.1-sol --reasoning-effort high --out runs/dolphinbench-icl
DOLPHINBENCH_DIR=$DATASETS_DIR/dolphinbench bun run grade:dolphinbench -- --run-dir runs/dolphinbench-log
```

### LongMemEval V1 (S and M)

```sh
bun run eval:lme-v1:sessions -- --dataset $DATASETS_DIR/longmemeval-v1/longmemeval_s_cleaned.json --split s --model gpt-6.1-sol --reasoning-effort high --out runs/lme-v1-s
bun run eval:lme-v1:icl -- --dataset $DATASETS_DIR/longmemeval-v1/longmemeval_s_cleaned.json --split s --model gpt-6.1-sol --reasoning-effort high --out runs/lme-v1-s-icl
bun run grade:lme-v1 -- --run-dir runs/lme-v1-s
```

### LongMemEval V2 (Small Vision)

```sh
bun run eval:lme-v2:ingest -- --trajectories <trajectories.jsonl> --storage <storage-dir>
bun run eval:lme-v2:query -- --base <storage-dir> --sandbox <sandbox-dir> --out <out-json>
```

To run the full 451-question Small Vision split through the upstream harness, pass `benchmarks/longmemeval-v2/adapter.py` (`TardigradeMemory`) to `vendor/LongMemEval-V2/benchmarks/longmemeval_v2/run_eval.py`.

### BEAM (100K, 500K, 1M, 10M)

```sh
bun run eval:beam:log -- --data-dir $DATASETS_DIR/beam/100k/exported --model gpt-6.1-sol --reasoning-effort high --prompt-v2 --out runs/beam-100k
bun run eval:beam:log -- --data-dir $DATASETS_DIR/beam-10m/exported --model gpt-6.1-sol --reasoning-effort high --out runs/beam-10m
bun run eval:beam:icl -- --data-dir $DATASETS_DIR/beam/100k/exported --model gpt-6.1-sol --reasoning-effort high --out runs/beam-100k-icl
bun run grade:beam -- --run-dir runs/beam-100k
```

Note: BEAM-100K, 500K, and 1M use `--prompt-v2` (tuned on 20 BEAM-100K questions). BEAM-10M, DolphinBench, LongMemEval V1, LongMemEval V2, and Continual Learning Bench use generic prompts.

### Continual Learning Bench (`database_exploration`)

Copy or symlink `benchmarks/cl-bench/tardigrade_sessions` (raw logs) and `benchmarks/cl-bench/tardigrade` (dreaming) into `vendor/continual-learning-bench/src/systems/`, then run the upstream `database_exploration` schedule with `--system tardigrade_sessions` or `--system tardigrade`. The Python adapter automatically spawns `benchmarks/cl-bench/sessions_sidecar.ts` via Bun.

## Upstream datasets

Datasets are hosted by their original authors:

- [DolphinBench](https://github.com/mem0ai/dolphinbench)
- [LongMemEval V1](https://arxiv.org/abs/2410.10813)
- [LongMemEval V2](https://arxiv.org/abs/2605.12493)
- [BEAM](https://arxiv.org/abs/2510.27246)
- [Continual Learning Bench](https://github.com/pgasawa/continual-learning-bench)
