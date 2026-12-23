# Agent Memory Benchmarks

Reproducible Tardigrade agent setups, custom `sessions` and `wiki` libraries, and benchmark runners for [The bitter lesson for agent memory](https://hatchery.build/blog/the-bitter-lesson-for-agent-memory) and [Part 2: Generating retrieval algorithms at test time](https://hatchery.build/blog/generating-retrieval-algorithms-at-test-time) (`benchmarks/frontier-memory/`).

Full evaluation trajectories, predictions, official grades, and cost logs are published on HuggingFace at [clavia-labs/agent-memory-benchmarks](https://huggingface.co/datasets/clavia-labs/agent-memory-benchmarks).

## Setup

Requires [Bun](https://bun.sh) (`>=1.4.0`) and [uv](https://docs.astral.sh/uv/) (Python 3.11+ dependencies are declared in `pyproject.toml`).

```sh
bun run setup
bun run smoke   # runs offline mock end-to-end tests across benchmarks
```

`bun run setup` pins `clavia-labs/tardigrade` (`593ca911`) in `vendor/tardigrade` (or links `TARDIGRADE_DIR` / sibling `../tardigrade`; pass `--fresh` to force a clean pinned clone). Pass `--upstream` to also clone pinned commits of `LongMemEval-V2` (`2cc8c540`) and `continual-learning-bench` (`5f8c50eb`) into `vendor/` and auto-symlink `benchmarks/cl-bench/tardigrade_sessions`.

Configure a generic model provider for the Tardigrade agent runners, plus any provider keys required by upstream benchmark graders:

```sh
# Tardigrade agent runners (works with OpenAI, Anthropic, OpenRouter, vLLM, Ollama, or any proxy)
export MODEL_BASE_URL=https://api.openai.com/v1   # or https://api.anthropic.com, https://openrouter.ai/api/v1
export MODEL_API_KEY=...
export MODEL_PROTOCOL=openai-responses            # or openai-chat-completions | anthropic-messages

# Upstream benchmark graders and harnesses (only needed when running those graders)
export OPENAI_API_KEY=...                         # LLM judge in DolphinBench, LongMemEval, and BEAM graders
export OPENROUTER_API_KEY=...                     # Qwen3.5-9B reader in LongMemEval V2

export DATASETS_DIR=/path/to/datasets
```

## Layout

```text
├── lib/
│   ├── model.ts               # Generic provider config (MODEL_BASE_URL, MODEL_API_KEY, MODEL_PROTOCOL)
│   ├── sessions.ts            # Multi-session SQLite/FTS5 library (sessions_list, sessions_search, sessions_read, sessions_query)
│   ├── wiki.ts                # Wiki library contract (wiki_list, wiki_read, wiki_search, wiki_links, wiki_note, wiki_notes, wiki_write, wiki_set_index)
│   └── bun-wiki.ts            # SQLite/FTS5 Bun backend for the wiki and dreaming loop
├── scripts/
│   ├── setup.ts               # Pins Tardigrade and optional upstream harnesses in vendor/
│   ├── smoke-test.ts          # Offline mock OpenAI Responses API end-to-end verification
│   ├── run-dolphinbench.ts    # Auto-detects DolphinBench .venv or uv Python
│   └── export-beam.py         # Converts upstream BEAM .parquet files into exported/conv_*.json
├── pyproject.toml             # uv-managed Python dependencies (openai, pyyaml, pyarrow)
└── benchmarks/
    ├── dolphinbench/          # Tardigrade log, sessions, and ICL runners + official grader
    ├── longmemeval-v1/        # LongMemEval V1 (S and M) sessions, log, and ICL runners + grader
    ├── longmemeval-v2/        # LongMemEval V2 Small Vision ingest/query tools + Python harness adapter
    ├── beam/                  # BEAM (100K, 500K, 1M, 10M) log and ICL runners + official grader
    └── cl-bench/              # Continual Learning Bench sidecar + tardigrade_sessions (log and log+wiki dreaming)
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

Run `bun run setup --upstream` once, then launch the unmodified upstream `xiaowu0162/LongMemEval-V2` harness with `TardigradeMemory` registered:

```sh
bun run eval:lme-v2 -- --memory-config-path benchmarks/longmemeval-v2/memory_config.json --trajectories-path <trajectories.json> --questions-path <questions.json> --output-dir runs/lme-v2
```

Individual ingest and query steps can also be invoked directly:

```sh
bun run eval:lme-v2:ingest -- --trajectories <trajectories.jsonl> --storage <storage-dir>
bun run eval:lme-v2:query -- --base <storage-dir> --sandbox <sandbox-dir> --out <out-json>
```

### BEAM (100K, 500K, 1M, 10M)

Export the upstream `.parquet` files once:

```sh
bun run export:beam -- --parquet $DATASETS_DIR/beam/100K.parquet --out $DATASETS_DIR/beam/100k/exported
```

Then run and grade:

```sh
bun run eval:beam:log -- --data-dir $DATASETS_DIR/beam/100k/exported --model gpt-6.1-sol --reasoning-effort high --prompt-v2 --out runs/beam-100k
bun run eval:beam:log -- --data-dir $DATASETS_DIR/beam-10m/exported --model gpt-6.1-sol --reasoning-effort high --out runs/beam-10m
bun run eval:beam:icl -- --data-dir $DATASETS_DIR/beam/100k/exported --model gpt-6.1-sol --reasoning-effort high --out runs/beam-100k-icl
bun run grade:beam -- --run-dir runs/beam-100k
```

Note: BEAM-100K, 500K, and 1M use `--prompt-v2` (tuned on 20 BEAM-100K questions). BEAM-10M, DolphinBench, LongMemEval V1, LongMemEval V2, and Continual Learning Bench use generic prompts.

### Continual Learning Bench (`database_exploration`)

Run `bun run setup --upstream` to clone `continual-learning-bench` (`5f8c50eb`) and automatically symlink `benchmarks/cl-bench/tardigrade_sessions` into `vendor/continual-learning-bench/src/systems/tardigrade_sessions`. Then run the upstream `database_exploration` schedule with `--system tardigrade_sessions` (`mode="log"` for raw logs or `mode="log+wiki"` for dreaming).

## Upstream datasets

Datasets are hosted by their original authors:

- [DolphinBench](https://github.com/mem0ai/dolphinbench)
- [LongMemEval V1](https://arxiv.org/abs/2410.10813)
- [LongMemEval V2](https://arxiv.org/abs/2605.12493)
- [BEAM](https://arxiv.org/abs/2510.27246)
- [Continual Learning Bench](https://github.com/pgasawa/continual-learning-bench)
