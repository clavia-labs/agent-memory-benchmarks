/**
 * Native Tardigrade solver for Frontier-Memory / Harbor benchmarks.
 *
 * Exposes `bash`, `read`, `write`, `edit` against the Harbor container and
 * `log_search` / `log_query` against the step-level 800-session SQLite FTS5 DB,
 * with the per-thread memory index pinned in the system prompt.
 */

import { Database } from "bun:sqlite"
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs"
import { dirname, join } from "node:path"
import { fileURLToPath } from "node:url"
import { Effect, Layer, Redacted, Schema } from "effect"
import { FetchHttpClient, HttpClient, HttpClientRequest } from "effect/http"
import { Rpc } from "effect/rpc"
import { Actor } from "@clavia/tardigrade-core"
import { Agent } from "@clavia/tardigrade-agent"
import { modelActs, modelInfo, modelServices } from "@clavia/tardigrade-agent/services/model"
import { defineLibrary, MethodDescription, MethodHints } from "@clavia/tardigrade-libraries"
import { inferenceLayer } from "@clavia/tardigrade-model/services"
import { ModelLock, modelLockOf, modelLockService } from "@clavia/tardigrade-model/lock"
import { BindingSettings, ModelSelection } from "@clavia/tardigrade-model/settings"
import { host } from "../../vendor/tardigrade/packages/platform/src/bun/index.ts"

export const DEFAULT_PROVIDER = "openai-compat"
export const DEFAULT_BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
export const DEFAULT_MODEL = "thinkingmachines/Inkling-2-Small"
export const DEFAULT_CONTEXT_WINDOW = 131_072
export const DEFAULT_MAX_TOKENS = 65_536
export const DEFAULT_COMPACT_TRIGGER_RATIO = 0.8
export const DEFAULT_COMPACT_RETAIN_RATIO = 0.5
export const DEFAULT_OUTPUT_CHAR_LIMIT = 12_000
export const DEFAULT_CMD_TIMEOUT_MS = 180_000
export const DEFAULT_INFERENCE_TIMEOUT_MS = 300_000
export const DEFAULT_REASONING_EFFORT = ""
export const DEFAULT_SEARCH_LIMIT = 12
export const DEFAULT_OUT_DIR = "experiments/frontier-memory/out/tardigrade_fm_solver"
export const DEFAULT_DB_PATH = "experiments/frontier-memory/out/corpus_surprise_policies/corpus_steps_800.sqlite"
export const DEFAULT_INDEX_PATH = "experiments/frontier-memory/out/corpus_surprise_policies/unified_index_800.txt"
export const DEFAULT_TURN_ID = "solve-main"
export const DEFAULT_MAX_RESUME_ATTEMPTS = 4
export const DEFAULT_PRICE_INPUT_PER_M = 5.0
export const DEFAULT_PRICE_CACHE_WRITE_PER_M = 6.25
export const DEFAULT_PRICE_CACHE_READ_PER_M = 0.5
export const DEFAULT_PRICE_OUTPUT_PER_M = 25.0
export const DEFAULT_VEC_SERVER_URL = ""
export const DEFAULT_AUTO_RECALL_K = 15
export const DEFAULT_RECENCY_WEIGHT = 0.08
export const DEFAULT_ENABLE_CODE_MODE = false
export const DEFAULT_INFER_BASE_URL = "https://openrouter.ai/api/v1"
export const DEFAULT_INFER_MODEL = "openai/gpt-oss-120b"
export const DEFAULT_INFER_PROVIDER_ORDER = "Cerebras"
export const DEFAULT_INFER_REASONING_EFFORT = "low"
export const DEFAULT_INFER_MAX_TOKENS = 1024
export const DEFAULT_INFER_MAX_CALLS = 24
export const DEFAULT_INFER_CONCURRENCY = 8
export const DEFAULT_CODE_TIMEOUT_MS = 60_000
export const DEFAULT_CODE_OUTPUT_CHAR_LIMIT = 8_000

const parseArg = (name: string, fallback: string): string => {
  const idx = process.argv.indexOf(`--${name}`)
  return idx !== -1 && process.argv[idx + 1] !== undefined ? process.argv[idx + 1]! : fallback
}

const loadDotEnvKey = (key: string): string => {
  if (process.env[key]) return process.env[key]!
  for (const envPath of [".env", "experiments/frontier-memory/.env"]) {
    if (!existsSync(envPath)) continue
    for (const line of readFileSync(envPath, "utf-8").split(/\r?\n/)) {
      const trimmed = line.trim()
      if (!trimmed || trimmed.startsWith("#") || !trimmed.includes("=")) continue
      const eq = trimmed.indexOf("=")
      if (trimmed.slice(0, eq).trim() === key) return trimmed.slice(eq + 1).trim()
    }
  }
  return ""
}

const provider = parseArg("provider", DEFAULT_PROVIDER)
const baseUrl = parseArg(
  "base-url",
  provider === "openai"
    ? "https://api.openai.com/v1"
    : provider === "anthropic"
      ? "https://api.anthropic.com"
      : provider === "openrouter"
        ? "https://openrouter.ai/api/v1"
        : DEFAULT_BASE_URL
)
const modelId = parseArg("model", DEFAULT_MODEL)
const container = parseArg("container", "")
const execBridgeUrl = parseArg("exec-bridge-url", "")
const cwd = parseArg("cwd", process.cwd())
const instructionFile = parseArg("instruction-file", "")
const instructionArg = parseArg("instruction", "")
const outDir = parseArg("out-dir", DEFAULT_OUT_DIR)
const dbPath = parseArg("db", DEFAULT_DB_PATH)
const indexFile = parseArg("index-file", DEFAULT_INDEX_PATH)
const contextWindow = Number(parseArg("context-window", String(DEFAULT_CONTEXT_WINDOW)))
const maxTokens = Number(parseArg("max-tokens", String(DEFAULT_MAX_TOKENS)))
const compactTriggerRatio = Number(parseArg("compact-trigger-ratio", String(DEFAULT_COMPACT_TRIGGER_RATIO)))
const compactRetainRatio = Number(parseArg("compact-retain-ratio", String(DEFAULT_COMPACT_RETAIN_RATIO)))
const outputCharLimit = Number(parseArg("output-char-limit", String(DEFAULT_OUTPUT_CHAR_LIMIT)))
const cmdTimeoutMs = Number(parseArg("cmd-timeout-ms", String(DEFAULT_CMD_TIMEOUT_MS)))
const inferenceTimeoutMs = Number(parseArg("inference-timeout-ms", String(DEFAULT_INFERENCE_TIMEOUT_MS)))
const reasoningEffort = parseArg("reasoning-effort", DEFAULT_REASONING_EFFORT)
const authHeader = parseArg("auth-header", "")
const turnId = parseArg("turn-id", DEFAULT_TURN_ID)
const maxResumeAttempts = Math.max(0, Math.floor(Number(parseArg("max-resume-attempts", String(DEFAULT_MAX_RESUME_ATTEMPTS)))))
const priceInputPerM = Number(parseArg("price-input-per-m", String(DEFAULT_PRICE_INPUT_PER_M)))
const priceCacheWritePerM = Number(parseArg("price-cache-write-per-m", String(DEFAULT_PRICE_CACHE_WRITE_PER_M)))
const priceCacheReadPerM = Number(parseArg("price-cache-read-per-m", String(DEFAULT_PRICE_CACHE_READ_PER_M)))
const priceOutputPerM = Number(parseArg("price-output-per-m", String(DEFAULT_PRICE_OUTPUT_PER_M)))
const vecServerUrl = parseArg("vec-server-url", DEFAULT_VEC_SERVER_URL).replace(/\/+$/, "")
const autoRecallK = Math.max(0, Math.floor(Number(parseArg("auto-recall-k", String(DEFAULT_AUTO_RECALL_K)))))
const recencyWeight = Number(parseArg("recency-weight", String(DEFAULT_RECENCY_WEIGHT)))
const enableCodeMode = ["1", "true", "yes"].includes(
  parseArg("enable-code-mode", String(DEFAULT_ENABLE_CODE_MODE)).toLowerCase()
)
const inferBaseUrl = parseArg("infer-base-url", DEFAULT_INFER_BASE_URL).replace(/\/+$/, "")
const inferAuthHeader = parseArg("infer-auth-header", "")
const inferModel = parseArg("infer-model", DEFAULT_INFER_MODEL)
const inferProviderOrder = parseArg("infer-provider-order", DEFAULT_INFER_PROVIDER_ORDER)
  .split(",")
  .map((s) => s.trim())
  .filter(Boolean)
const inferReasoningEffort = parseArg("infer-reasoning-effort", DEFAULT_INFER_REASONING_EFFORT)
const inferMaxTokens = Math.max(64, Math.floor(Number(parseArg("infer-max-tokens", String(DEFAULT_INFER_MAX_TOKENS)))))
const inferMaxCalls = Math.max(1, Math.floor(Number(parseArg("infer-max-calls", String(DEFAULT_INFER_MAX_CALLS)))))
const inferConcurrency = Math.max(
  1,
  Math.floor(Number(parseArg("infer-concurrency", String(DEFAULT_INFER_CONCURRENCY))))
)
const codeTimeoutMs = Math.max(1000, Math.floor(Number(parseArg("code-timeout-ms", String(DEFAULT_CODE_TIMEOUT_MS)))))
const codeOutputCharLimit = Math.max(
  500,
  Math.floor(Number(parseArg("code-output-char-limit", String(DEFAULT_CODE_OUTPUT_CHAR_LIMIT))))
)
const inferApiKey = parseArg(
  "infer-api-key",
  inferAuthHeader === "x-bf-vk" || inferBaseUrl.includes("bifrost")
    ? loadDotEnvKey("BIFROST_API_KEY") || loadDotEnvKey("OPENAI_API_KEY") || ""
    : loadDotEnvKey("OPENROUTER_API_KEY") || loadDotEnvKey("OPENAI_API_KEY") || ""
)
const mcpServersRaw = parseArg("mcp-servers", "[]")
const mcpServers: Array<{ name: string; transport?: string; url: string }> = (() => {
  try {
    const parsed = JSON.parse(mcpServersRaw)
    return Array.isArray(parsed) ? parsed.filter((s) => s && typeof s.name === "string" && typeof s.url === "string") : []
  } catch {
    return []
  }
})()
const apiKey = parseArg(
  "api-key",
  authHeader
    ? loadDotEnvKey("BIFROST_API_KEY") || loadDotEnvKey("MODEL_API_KEY")
    : provider === "openai"
      ? loadDotEnvKey("OPENAI_API_KEY")
      : provider === "anthropic"
        ? loadDotEnvKey("ANTHROPIC_API_KEY")
        : provider === "openrouter"
          ? loadDotEnvKey("OPENROUTER_API_KEY")
          : loadDotEnvKey("TINKER_API_KEY") || "local-mlx"
)

const instruction = instructionFile ? readFileSync(instructionFile, "utf-8") : instructionArg
if (!instruction.trim()) {
  console.error("Usage: bun run tardigrade_fm_solver.ts --instruction-file <path> [--container <id> | --cwd <dir>]")
  process.exit(1)
}

const truncate = (text: string, limit: number): string => {
  if (text.length <= limit) return text
  const half = Math.floor(limit / 2)
  return `${text.slice(0, half)}\n... [truncated ${text.length - limit} chars] ...\n${text.slice(-half)}`
}

const execInTarget = async (argv: string[], stdinText?: string): Promise<{ out: string; err: string; code: number }> => {
  if (execBridgeUrl) {
    const resp = await globalThis.fetch(execBridgeUrl, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ argv, stdin: stdinText ?? null, timeout_ms: cmdTimeoutMs }),
    })
    if (!resp.ok) {
      return { out: "", err: `exec bridge HTTP ${resp.status}: ${(await resp.text()).slice(0, 300)}`, code: 1 }
    }
    return (await resp.json()) as { out: string; err: string; code: number }
  }
  const fullArgv = container ? ["docker", "exec", ...(stdinText !== undefined ? ["-i"] : []), container, ...argv] : argv
  const proc = Bun.spawn(fullArgv, {
    cwd: container ? undefined : cwd,
    stdin: stdinText !== undefined ? new Blob([stdinText]) : undefined,
    stdout: "pipe",
    stderr: "pipe",
  })
  const timer = setTimeout(() => proc.kill(), cmdTimeoutMs)
  const [out, err, code] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ])
  clearTimeout(timer)
  return { out, err, code }
}

let stepCount = 0

// Workspace tools: bash, read, write, edit
const workspaceDef = defineLibrary({
  name: "workspace",
  toolNames: {
    bash: "bash",
    read: "read",
    write: "write",
    edit: "edit",
  },
  description: "Inspect and modify files and execute shell commands in the task workspace.",
  methods: [
    Rpc.make("bash", {
      payload: Schema.Struct({ command: Schema.String }),
      success: Schema.String,
      error: Schema.String,
    }).annotate(MethodDescription, "Execute a bash command in the task workspace and return exit code, stdout, and stderr."),
    Rpc.make("read", {
      payload: Schema.Struct({
        path: Schema.String,
        offset: Schema.optionalKey(Schema.Number),
        limit: Schema.optionalKey(Schema.Number),
      }),
      success: Schema.String,
      error: Schema.String,
    })
      .annotate(MethodDescription, "Read a file from the task workspace with 1-indexed line numbers. Optional offset (1-based start line) and limit (number of lines).")
      .annotate(MethodHints, { readOnlyHint: true }),
    Rpc.make("write", {
      payload: Schema.Struct({
        path: Schema.String,
        content: Schema.String,
      }),
      success: Schema.String,
      error: Schema.String,
    }).annotate(MethodDescription, "Create or overwrite a file in the task workspace with the given content."),
    Rpc.make("edit", {
      payload: Schema.Struct({
        path: Schema.String,
        old_string: Schema.String,
        new_string: Schema.String,
      }),
      success: Schema.String,
      error: Schema.String,
    }).annotate(MethodDescription, "Replace an exact unique occurrence of old_string with new_string in a file in the task workspace."),
  ],
})

const workspace = workspaceDef.implement({
  bash: ({ command }) =>
    Effect.tryPromise({
      try: async () => {
        stepCount += 1
        console.log(`  [step ${stepCount}] bash: ${command.replace(/\s+/g, " ").slice(0, 120)}`)
        const { out, err, code } = await execInTarget(["bash", "-lc", command])
        const combined = [out.trim(), err.trim() ? `[stderr]\n${err.trim()}` : ""].filter(Boolean).join("\n")
        return truncate(`exit_code=${code}\n${combined || "(no output)"}`, outputCharLimit)
      },
      catch: (e) => String(e),
    }),
  read: ({ path, offset, limit }) =>
    Effect.tryPromise({
      try: async () => {
        stepCount += 1
        console.log(`  [step ${stepCount}] read: ${path}${offset ? `:${offset}` : ""}`)
        const { out, err, code } = await execInTarget(["cat", "--", path])
        if (code !== 0) return `Error reading ${path} (exit ${code}): ${err.trim()}`
        const lines = out.split("\n")
        const start = Math.max(1, Math.floor(offset ?? 1))
        const count = Math.max(1, Math.floor(limit ?? 400))
        const slice = lines.slice(start - 1, start - 1 + count)
        const numbered = slice.map((line, i) => `${start + i}: ${line}`).join("\n")
        const footer =
          start - 1 + slice.length < lines.length
            ? `\n... [${lines.length} total lines; pass offset=${start + slice.length} to read more]`
            : ""
        return truncate(numbered + footer, outputCharLimit)
      },
      catch: (e) => String(e),
    }),
  write: ({ path, content }) =>
    Effect.tryPromise({
      try: async () => {
        stepCount += 1
        console.log(`  [step ${stepCount}] write: ${path} (${content.length} chars)`)
        const { err, code } = await execInTarget(
          ["sh", "-c", 'mkdir -p "$(dirname "$1")" && cat > "$1"', "_", path],
          content
        )
        if (code !== 0) return `Error writing ${path} (exit ${code}): ${err.trim()}`
        return `Wrote ${content.length} chars to ${path}`
      },
      catch: (e) => String(e),
    }),
  edit: ({ path, old_string, new_string }) =>
    Effect.tryPromise({
      try: async () => {
        stepCount += 1
        console.log(`  [step ${stepCount}] edit: ${path}`)
        const { out, err, code } = await execInTarget(["cat", "--", path])
        if (code !== 0) return `Error reading ${path} (exit ${code}): ${err.trim()}`
        const firstIdx = out.indexOf(old_string)
        if (firstIdx === -1) return `Error: old_string not found in ${path}`
        if (out.indexOf(old_string, firstIdx + 1) !== -1) {
          return `Error: old_string appears multiple times in ${path}; provide more surrounding context`
        }
        const updated = out.slice(0, firstIdx) + new_string + out.slice(firstIdx + old_string.length)
        const wr = await execInTarget(["sh", "-c", 'cat > "$1"', "_", path], updated)
        if (wr.code !== 0) return `Error writing ${path} (exit ${wr.code}): ${wr.err.trim()}`
        return `Edited ${path} (${old_string.length} -> ${new_string.length} chars)`
      },
      catch: (e) => String(e),
    }),
})

// Cross-session memory log tools: log_search (FTS5), log_query (read-only SQL + sqlite-vec embed()), and log_vec_search
if (process.platform === "darwin" && existsSync("/opt/homebrew/opt/sqlite/lib/libsqlite3.dylib")) {
  try {
    Database.setCustomSQLite("/opt/homebrew/opt/sqlite/lib/libsqlite3.dylib")
  } catch {
    // Ignore if already initialized
  }
}
const db = dbPath && existsSync(dbPath) ? new Database(dbPath, { readonly: true }) : null
let scratchDb: Database | null = null
let scratchOutputSeq = 0
const replState: Record<string, unknown> = {}
if (db) {
  mkdirSync(outDir, { recursive: true })
  const scratchPath = `${outDir}/scratch.sqlite`
  scratchDb = new Database(scratchPath)
  scratchDb.exec(
    "CREATE TABLE IF NOT EXISTS outputs (id TEXT PRIMARY KEY, chars INTEGER NOT NULL, content TEXT NOT NULL)"
  )
  scratchDb.exec("CREATE TABLE IF NOT EXISTS state (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
  for (const row of scratchDb.query<{ key: string; value: string }, []>("SELECT key, value FROM state").all()) {
    try {
      replState[row.key] = JSON.parse(row.value)
    } catch {
      replState[row.key] = row.value
    }
  }
  db.exec(`ATTACH DATABASE '${scratchPath.replaceAll("'", "''")}' AS scratch`)
}
const isV2EventsDb = Boolean(
  db?.query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE type='table' AND name='events'").get()
)
const hasSignalCols = Boolean(
  isV2EventsDb &&
    db
      ?.query<{ name: string }, []>("PRAGMA table_info(events)")
      .all()
      .some((c) => c.name === "peak_nll" || c.name === "valence")
)
const hasEventsVec = Boolean(
  db?.query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE name='events_vec'").get()
)
const hasSessionsTable = Boolean(
  isV2EventsDb &&
    db?.query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE type='table' AND name='sessions'").get()
)
const hasSessionsVec = Boolean(
  hasSessionsTable &&
    db?.query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE name='sessions_vec'").get()
)
let hasSqliteVec = false
if (db && hasEventsVec) {
  const extName = `vec0-${process.platform}-${process.arch}.${process.platform === "darwin" ? "dylib" : "so"}`
  const extPath = join(dirname(fileURLToPath(import.meta.url)), "sqlite_vec", extName)
  if (existsSync(extPath)) {
    try {
      db.loadExtension(extPath, "sqlite3_vec_init")
      hasSqliteVec = true
      console.log(`[tardigrade-fm-solver] Loaded sqlite-vec (${extName})`)
    } catch (e) {
      console.log(`[tardigrade-fm-solver] sqlite-vec load warning: ${String(e)}`)
    }
  }
}
const ftsTable = isV2EventsDb ? "events_fts" : "steps_fts"

const sanitizeFts = (query: string): string => {
  const tokens = query
    .replace(/[^\w\s-]/g, " ")
    .split(/\s+/)
    .filter((t) => t.length > 0)
  if (tokens.length === 0) return '""'
  return tokens.map((t) => `"${t.replace(/"/g, '""')}"`).join(" ")
}

const logQueryDesc = isV2EventsDb
  ? [
      "Run a read-only SQL query against the unified prior-session event SQLite database.",
      `Tables: ${hasSignalCols ? "`events(session_id, step, role, text, peak_nll, valence)`" : "`events(session_id, step, role, text)`"}, \`events_fts\` (FTS5 over text, join on rowid)${hasSqliteVec ? ", `events_vec` (sqlite-vec float[1024] cosine, join on rowid)" : ""}${hasSessionsTable ? `, ${hasSignalCols ? "`sessions(session_id, num_steps, summary, max_peak_nll, net_valence)`" : "`sessions(session_id, num_steps, summary)`"}, \`sessions_fts\` (FTS5 over summary, join on rowid)${hasSqliteVec && hasSessionsVec ? ", `sessions_vec` (sqlite-vec float[1024] cosine over summaries, join on rowid)" : ""}` : ""}.`,
      ...(hasSignalCols
        ? ["`peak_nll` is token surprise; `valence` is approval/rejection (>0 approval, <0 rejection, 0 neutral)."]
        : []),
      ...(hasSqliteVec
        ? ["You can call `embed('your query')` directly in SQL for vector KNN."]
        : []),
    ].join(" ")
  : "Run a read-only SQL query against the unified 800-session corpus SQLite database. Tables: `steps(session_id, step, role, text)`, `steps_fts`, `sessions(session_id, num_steps, approved, app753, app963, rej190, bi115, max_peak_nll, task_step, task_preview, last_step, last_user)`, `surprise_events(session_id, step, peak_nll, mean_nll, peak_token, boilerplate, user_text)`, `memory_index(id, kind, session_id, from_step, through_step, approved, content)`. Example: `SELECT step, role, text FROM steps WHERE session_id = 't0042' AND step BETWEEN 0 AND 14 ORDER BY step`."

const logDef = defineLibrary({
  name: "log",
  toolNames: {
    search: "log_search",
    query: "log_query",
  },
  description: "Search and query prior session transcripts by session_id and step range.",
  methods: [
    Rpc.make("search", {
      payload: Schema.Struct({
        query: Schema.String,
        session_id: Schema.optionalKey(Schema.String),
        limit: Schema.optionalKey(Schema.Number),
      }),
      success: Schema.String,
      error: Schema.String,
    })
      .annotate(
        MethodDescription,
        "Full-text search across prior session logs. Pass session_id to search within a single session, or omit session_id to search all sessions. Returns matching session_id, step, role, and snippet."
      )
      .annotate(MethodHints, { readOnlyHint: true }),
    Rpc.make("query", {
      payload: Schema.Struct({
        sql: Schema.String,
      }),
      success: Schema.String,
      error: Schema.String,
    })
      .annotate(MethodDescription, logQueryDesc)
      .annotate(MethodHints, { readOnlyHint: true }),
  ],
})

const stripBlobs = (row: unknown): unknown => {
  if (!row || typeof row !== "object") return row
  const out: Record<string, unknown> = {}
  for (const [k, v] of Object.entries(row as Record<string, unknown>)) {
    if (v instanceof Uint8Array || Buffer.isBuffer(v)) {
      out[k] = `<blob ${v.byteLength} bytes>`
    } else {
      out[k] = v
    }
  }
  return out
}

const embedTexts = async (texts: string[]): Promise<Uint8Array[]> => {
  if (!vecServerUrl) throw new Error("No --vec-server-url configured for embed().")
  const resp = await globalThis.fetch(`${vecServerUrl}/embed`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ texts }),
  })
  if (!resp.ok) throw new Error(`embed server HTTP ${resp.status}: ${(await resp.text()).slice(0, 200)}`)
  const data = (await resp.json()) as { embeddings_b64?: string[] }
  const b64s = data.embeddings_b64 ?? []
  return b64s.map((s) => new Uint8Array(Buffer.from(s, "base64")))
}

const resolveSqlEmbeds = async (sql: string): Promise<{ sql: string; params: Uint8Array[] }> => {
  const re = /\bembed\s*\(\s*('(?:''|[^'])*'|"(?:""|[^"])*")\s*\)/gi
  const literals: string[] = []
  const rewritten = sql.replace(re, (_match, rawLit: string) => {
    const q = rawLit[0]
    const unescaped = rawLit.slice(1, -1).replaceAll(q + q, q)
    literals.push(unescaped)
    return "?"
  })
  if (literals.length === 0) return { sql, params: [] }
  const params = await embedTexts(literals)
  return { sql: rewritten, params }
}

const logLib = logDef.implement({
  search: ({ query, session_id, limit }) =>
    Effect.sync(() => {
      stepCount += 1
      const lim = Math.min(30, Math.max(1, Math.floor(limit ?? DEFAULT_SEARCH_LIMIT)))
      console.log(`  [step ${stepCount}] log_search: q=${JSON.stringify(query)} sid=${session_id ?? "*"}`)
      if (!db) return "No corpus log database configured."
      const fts = sanitizeFts(query)
      try {
        const rows = isV2EventsDb
          ? session_id
            ? db
                .query<{ session_id: string; step: number; role: string; snippet: string }, [string, string, number]>(
                  `SELECT e.session_id, e.step, e.role, snippet(events_fts, 0, '<<', '>>', '...', 36) AS snippet FROM events_fts f JOIN events e ON e.rowid = f.rowid WHERE events_fts MATCH ? AND e.session_id = ? ORDER BY bm25(events_fts) LIMIT ?`
                )
                .all(fts, session_id, lim)
            : db
                .query<{ session_id: string; step: number; role: string; snippet: string }, [string, number]>(
                  `SELECT e.session_id, e.step, e.role, snippet(events_fts, 0, '<<', '>>', '...', 36) AS snippet FROM events_fts f JOIN events e ON e.rowid = f.rowid WHERE events_fts MATCH ? ORDER BY bm25(events_fts) LIMIT ?`
                )
                .all(fts, lim)
          : session_id
            ? db
                .query<{ session_id: string; step: number; role: string; snippet: string }, [string, string, number]>(
                  `SELECT session_id, step, role, snippet(${ftsTable}, 3, '<<', '>>', '...', 36) AS snippet FROM ${ftsTable} WHERE ${ftsTable} MATCH ? AND session_id = ? ORDER BY bm25(${ftsTable}) LIMIT ?`
                )
                .all(fts, session_id, lim)
            : db
                .query<{ session_id: string; step: number; role: string; snippet: string }, [string, number]>(
                  `SELECT session_id, step, role, snippet(${ftsTable}, 3, '<<', '>>', '...', 36) AS snippet FROM ${ftsTable} WHERE ${ftsTable} MATCH ? ORDER BY bm25(${ftsTable}) LIMIT ?`
                )
                .all(fts, lim)
        if (rows.length === 0) return `No matches for ${JSON.stringify(query)}${session_id ? ` in ${session_id}` : ""}.`
        const out = rows
          .map((r) => `${r.session_id} [step ${r.step} ${r.role}]: ${r.snippet.replace(/\s+/g, " ")}`)
          .join("\n")
        return truncate(out, outputCharLimit)
      } catch (e) {
        return `Search error: ${String(e)}`
      }
    }),
  query: ({ sql }) =>
    Effect.tryPromise({
      try: async () => {
        stepCount += 1
        const trimmed = sql.trim()
        console.log(`  [step ${stepCount}] log_query: ${trimmed.replace(/\s+/g, " ").slice(0, 140)}`)
        if (!db) return "No corpus log database configured."
        if (!/^(select|with|pragma)\b/i.test(trimmed)) {
          return "Error: log_query only allows read-only SELECT / WITH / PRAGMA queries."
        }
        try {
          const { sql: finalSql, params } = await resolveSqlEmbeds(trimmed)
          const rows = (params.length > 0 ? db.query(finalSql).all(...params) : db.query(finalSql).all()).map(
            stripBlobs
          )
          if (rows.length === 0) return "(0 rows)"
          return truncate(JSON.stringify(rows, null, 2), outputCharLimit)
        } catch (e) {
          return `SQL error: ${String(e)}`
        }
      },
      catch: (e) => String(e),
    }),
})

interface VecSearchHit {
  session_id: string
  step: number
  role: string
  sim: number
  score: number
  peak_nll: number | null
  valence?: number | null
  app753?: number | null
  app963?: number | null
  rej190?: number | null
  bi115?: number | null
  snippet: string
}

const sessionOrdinal = (sid: string): number => {
  const m = sid.match(/(\d+)/)
  return m ? Number(m[1]) : 0
}

const queryVecEvents = async (query: string, limit: number, recWeight: number): Promise<VecSearchHit[]> => {
  if (!vecServerUrl) return []
  if (db && hasSqliteVec) {
    const [qVec] = await embedTexts([query])
    if (!qVec) return []
    const fetchK = Math.min(200, Math.max(limit * 4, 60))
    const rows = db
      .query<
        {
          session_id: string
          step: number
          role: string
          text: string
          peak_nll?: number | null
          valence?: number | null
          distance: number
        },
        [Uint8Array, number]
      >(
        hasSignalCols
          ? `SELECT e.session_id, e.step, e.role, e.text, e.peak_nll, e.valence, v.distance
             FROM events_vec v
             JOIN events e ON e.rowid = v.rowid
             WHERE v.embedding MATCH ? AND k = ?
             ORDER BY v.distance`
          : `SELECT e.session_id, e.step, e.role, e.text, NULL AS peak_nll, NULL AS valence, v.distance
             FROM events_vec v
             JOIN events e ON e.rowid = v.rowid
             WHERE v.embedding MATCH ? AND k = ?
             ORDER BY v.distance`
      )
      .all(qVec, fetchK)
    const maxOrd = 800
    return rows
      .map((r) => {
        const sim = 1 - r.distance
        const recNorm = Math.min(1, Math.max(0, sessionOrdinal(r.session_id) / maxOrd))
        return {
          session_id: r.session_id,
          step: r.step,
          role: r.role,
          sim,
          score: sim + recWeight * recNorm,
          peak_nll: r.peak_nll,
          valence: r.valence,
          snippet: (r.text || "").replace(/\s+/g, " ").slice(0, 320),
        }
      })
      .sort((a, b) => b.score - a.score)
      .slice(0, limit)
  }
  const resp = await globalThis.fetch(`${vecServerUrl}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, limit, recency_weight: recWeight }),
  })
  if (!resp.ok) throw new Error(`vec server HTTP ${resp.status}: ${(await resp.text()).slice(0, 200)}`)
  const data = (await resp.json()) as { results?: VecSearchHit[] }
  return data.results ?? []
}

const formatVecHits = (hits: VecSearchHit[]): string =>
  hits
    .map((h) => {
      const nll = h.peak_nll != null ? ` nll=${h.peak_nll.toFixed(1)}` : ""
      const val =
        h.valence != null
          ? ` valence=${h.valence.toFixed(2)}`
          : h.app753 != null
            ? ` app753=${h.app753} app963=${h.app963} rej190=${h.rej190} bi115=${h.bi115}`
            : ""
      return `${h.session_id}:${h.step} [${h.role}] (sim=${h.sim.toFixed(3)} score=${h.score.toFixed(3)}${nll}${val}): ${h.snippet}`
    })
    .join("\n")

const vecDef = defineLibrary({
  name: "vec",
  toolNames: { search: "log_vec_search" },
  description: "SQL-native semantic vector search over all past events (recency-weighted).",
  methods: [
    Rpc.make("search", {
      payload: Schema.Struct({
        query: Schema.String,
        limit: Schema.optionalKey(Schema.Number),
        recency_weight: Schema.optionalKey(Schema.Number),
      }),
      success: Schema.String,
      error: Schema.String,
    })
      .annotate(
        MethodDescription,
        "Semantic vector search across all 50,056 past events via sqlite-vec (favoring more recent sessions by default). Returns session_id:step, role, similarity, peak_nll surprise, valence (>0 approval, <0 rejection), and snippet."
      )
      .annotate(MethodHints, { readOnlyHint: true }),
  ],
})

const vecLib = vecDef.implement({
  search: ({ query, limit, recency_weight }) =>
    Effect.tryPromise({
      try: async () => {
        stepCount += 1
        const lim = Math.min(30, Math.max(1, Math.floor(limit ?? DEFAULT_SEARCH_LIMIT)))
        const rw = recency_weight !== undefined ? Number(recency_weight) : recencyWeight
        console.log(`  [step ${stepCount}] log_vec_search: q=${JSON.stringify(query.slice(0, 80))} lim=${lim} rw=${rw}`)
        const hits = await queryVecEvents(query, lim, rw)
        if (hits.length === 0) return `No vector matches for ${JSON.stringify(query)}.`
        return truncate(formatVecHits(hits), outputCharLimit)
      },
      catch: (e) => String(e),
    }),
})

let autoRecallText = ""
if (vecServerUrl && autoRecallK > 0) {
  try {
    const recalled = await queryVecEvents(instruction, autoRecallK, recencyWeight)
    if (recalled.length > 0) {
      autoRecallText = [
        `# AUTO-RECALLED PAST EVENTS (top ${recalled.length} by sqlite-vec cosine similarity, recency_weight=${recencyWeight})`,
        enableCodeMode
          ? hasSignalCols
            ? "Per-event signals: `nll` = peak_nll surprise, `valence` = approval/rejection (>0 approval, <0 rejection, 0 neutral). Use `execute` with `threads.query(sql)` (and `embed('...')` on `events_vec`) + parallel `infer.run(...)` to inspect full sessions around any `session_id:step`."
            : "Use `execute` with `threads.query(sql)` (and `embed('...')` on `events_vec`) + parallel `infer.run(...)` to inspect full sessions around any `session_id:step`."
          : hasSignalCols
            ? "Per-event signals: `nll` = peak_nll surprise, `valence` = approval/rejection (>0 approval, <0 rejection, 0 neutral). Use `log_query(sql)` (with optional `embed('...')` on `events_vec`) to inspect full sessions around any `session_id:step`."
            : "Use `log_query(sql)` (with optional `embed('...')` on `events_vec`) to inspect full sessions around any `session_id:step`.",
        "",
        formatVecHits(recalled),
      ].join("\n")
      console.log(`[tardigrade-fm-solver] Auto-recalled ${recalled.length} events via sqlite-vec`)
    }
  } catch (e) {
    console.log(`[tardigrade-fm-solver] Auto-recall warning: ${String(e)}`)
  }
}

const renderMemoryIndexFromDb = (database: Database): string => {
  try {
    const hasTable = database
      .query<{ name: string }, []>("SELECT name FROM sqlite_master WHERE type='table' AND name='memory_index'")
      .get()
    if (!hasTable) return ""
    const rules = database
      .query<{ content: string }, []>("SELECT content FROM memory_index WHERE kind = 'rule' ORDER BY id ASC")
      .all()
      .map((r) => r.content)
      .join("\n\n")
    const threads = database
      .query<{ content: string }, []>("SELECT content FROM memory_index WHERE kind = 'thread' ORDER BY id ASC")
      .all()
      .map((r) => r.content)
      .join("\n")
    if (!rules && !threads) return ""
    return [
      "# MEMORY INDEX (built from 800 prior sessions in one global SQLite sink)",
      "This index has two parts:",
      "1. **Distilled cross-session rules** synthesized from high-surprise user corrections across prior sessions.",
      "2. **Prior session threads** (one line per session with chronological `[step]` pointers; `APPROVED` marks workflows the user explicitly accepted).",
      "Tools:",
      "- `log_query(sql)`: read-only SQL over `steps`, `steps_fts`, `sessions`, `surprise_events`, and `memory_index`.",
      "- `log_search(query, session_id?)`: FTS5 keyword search across all sessions or inside one `session_id`.",
      ...(rules ? ["", "## DISTILLED CROSS-SESSION RULES", rules] : []),
      ...(threads ? ["", "## PRIOR SESSION THREADS", threads] : []),
    ].join("\n")
  } catch {
    return ""
  }
}

const memoryIndexText =
  indexFile && existsSync(indexFile)
    ? readFileSync(indexFile, "utf-8").trim()
    : db
      ? renderMemoryIndexFromDb(db)
      : ""

const MCP_BRIDGE_PY = `
import json, sys, urllib.request, urllib.error

req_data = json.loads(sys.stdin.read())
url = req_data["url"]
action = req_data["action"]

def parse_body(raw, ctype):
    if "text/event-stream" in (ctype or ""):
        last = None
        for line in raw.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload:
                    try:
                        last = json.loads(payload)
                    except Exception:
                        pass
        return last if last is not None else {"raw": raw}
    return json.loads(raw) if raw.strip() else {}

def post_rpc(payload, sid=None):
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if sid:
        headers["Mcp-Session-Id"] = sid
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            new_sid = resp.headers.get("Mcp-Session-Id") or resp.headers.get("mcp-session-id") or sid
            body = resp.read().decode("utf-8", errors="replace")
            return parse_body(body, resp.headers.get("Content-Type", "")), new_sid
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        return {"error": f"HTTP {e.code}: {body[:1000]}"}, sid

init_res, sid = post_rpc({
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "tardigrade-fm-solver", "version": "0.1.0"},
    },
})
post_rpc({"jsonrpc": "2.0", "method": "notifications/initialized", "params": {}}, sid)

if action == "list":
    res, _ = post_rpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}, sid)
    print(json.dumps(res))
elif action == "call":
    res, _ = post_rpc({
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": req_data["tool"], "arguments": req_data.get("arguments") or {}},
    }, sid)
    print(json.dumps(res))
`

const mcpByName = new Map(mcpServers.map((s) => [s.name, s]))

const callMcpBridge = async (payload: Record<string, unknown>): Promise<any> => {
  const { out, err, code } = await execInTarget(["python3", "-c", MCP_BRIDGE_PY], JSON.stringify(payload))
  if (code !== 0) return { error: `MCP bridge exit ${code}: ${err.trim() || out.trim()}` }
  try {
    return JSON.parse(out.trim())
  } catch {
    return { raw: out.trim() }
  }
}

let mcpCatalogText = ""
if (mcpServers.length > 0) {
  const sections: string[] = []
  for (const srv of mcpServers) {
    const listed = await callMcpBridge({ url: srv.url, action: "list" })
    const toolsList = listed?.result?.tools
    if (Array.isArray(toolsList) && toolsList.length > 0) {
      const lines = toolsList.map((t: any) => {
        const desc = String(t.description ?? "").replace(/\s+/g, " ").slice(0, 180).toWellFormed()
        const schema = JSON.stringify(t.inputSchema ?? {}).slice(0, 450).toWellFormed()
        return `- \`${t.name}\`: ${desc} | args: ${schema}`
      })
      sections.push(`### MCP Server: \`${srv.name}\` (${srv.url})\n${lines.join("\n")}`)
      console.log(`[tardigrade-fm-solver] MCP ${srv.name}: discovered ${toolsList.length} tools`)
    } else {
      sections.push(`### MCP Server: \`${srv.name}\` (${srv.url})\n(failed to list tools: ${JSON.stringify(listed).slice(0, 200)})`)
      console.log(`[tardigrade-fm-solver] MCP ${srv.name}: list error ${JSON.stringify(listed).slice(0, 200)}`)
    }
  }
  mcpCatalogText =
    "# ATTACHED MCP SERVERS\nCall any tool below via `mcp_call({ server, tool, arguments })` (pass `arguments` as a JSON string, e.g. `'{\"path\":\"/\"}'`).\n\n" +
    sections.join("\n\n")
}

const mcpDef = defineLibrary({
  name: "mcp",
  toolNames: { call: "mcp_call" },
  description: "Invoke tools on attached MCP servers inside the task environment.",
  methods: [
    Rpc.make("call", {
      payload: Schema.Struct({
        server: Schema.String,
        tool: Schema.String,
        arguments: Schema.optionalKey(Schema.String),
      }),
      success: Schema.String,
      error: Schema.String,
    }).annotate(
      MethodDescription,
      "Call a tool on an attached MCP server. Pass `server` (e.g. 'world', 'company', 'teams', 'csm'), `tool` (exact tool name), and optional `arguments` as a JSON object string."
    ),
  ],
})

const mcpLib = mcpDef.implement({
  call: ({ server, tool, arguments: argsJson }) =>
    Effect.tryPromise({
      try: async () => {
        stepCount += 1
        console.log(`  [step ${stepCount}] mcp_call: ${server}.${tool}(${(argsJson ?? "{}").slice(0, 100)})`)
        const srv = mcpByName.get(server)
        if (!srv) return `Error: unknown MCP server '${server}'. Available: ${[...mcpByName.keys()].join(", ")}`
        let parsedArgs: Record<string, unknown> = {}
        if (argsJson && argsJson.trim()) {
          try {
            parsedArgs = JSON.parse(argsJson)
          } catch (e) {
            return `Error parsing arguments JSON: ${String(e)}`
          }
        }
        const res = await callMcpBridge({ url: srv.url, action: "call", tool, arguments: parsedArgs })
        const content = res?.result?.content
        if (Array.isArray(content)) {
          const text = content
            .map((c: any) => (c?.type === "text" ? String(c.text ?? "") : JSON.stringify(c)))
            .join("\n")
          return truncate(text || JSON.stringify(res), outputCharLimit)
        }
        return truncate(JSON.stringify(res, null, 2), outputCharLimit)
      },
      catch: (e) => String(e),
    }),
})

let inferCallCount = 0
let inferCostUsd = 0

const normalizeStrictSchema = (schema: unknown): unknown => {
  if (!schema || typeof schema !== "object" || Array.isArray(schema)) return schema
  const obj = { ...(schema as Record<string, unknown>) }
  if (obj.type === "object" && obj.properties && typeof obj.properties === "object") {
    const props: Record<string, unknown> = {}
    for (const [k, v] of Object.entries(obj.properties as Record<string, unknown>)) {
      props[k] = normalizeStrictSchema(v)
    }
    obj.properties = props
    if (!Array.isArray(obj.required)) {
      obj.required = Object.keys(props)
    }
    if (obj.additionalProperties === undefined) {
      obj.additionalProperties = false
    }
  } else if (obj.type === "array" && obj.items) {
    obj.items = normalizeStrictSchema(obj.items)
  }
  return obj
}

const runStatelessInfer = async (opts: {
  prompt: string
  schema?: Record<string, unknown>
  system?: string
  max_tokens?: number
}): Promise<unknown> => {
  if (!inferApiKey) throw new Error("No infer API key configured (OPENROUTER_API_KEY or --infer-api-key).")
  const messages: Array<{ role: string; content: string }> = []
  if (opts.system) messages.push({ role: "system", content: opts.system })
  messages.push({ role: "user", content: opts.prompt })
  const body: Record<string, unknown> = {
    model: inferModel,
    messages,
    max_tokens: opts.max_tokens ?? inferMaxTokens,
  }
  if (inferProviderOrder.length > 0 && inferBaseUrl.includes("openrouter")) {
    body.provider = { order: inferProviderOrder, allow_fallbacks: true }
  }
  if (inferReasoningEffort) {
    if (inferBaseUrl.includes("openrouter")) {
      body.reasoning = { effort: inferReasoningEffort }
    } else {
      body.reasoning_effort = inferReasoningEffort
    }
  }
  if (opts.schema) {
    body.response_format = {
      type: "json_schema",
      json_schema: {
        name: "infer_output",
        strict: true,
        schema: normalizeStrictSchema(opts.schema),
      },
    }
  }
  const inferHeaders: Record<string, string> = { "Content-Type": "application/json" }
  if (inferAuthHeader) {
    inferHeaders[inferAuthHeader] = inferApiKey
  } else {
    inferHeaders.Authorization = `Bearer ${inferApiKey}`
  }
  const resp = await globalThis.fetch(`${inferBaseUrl}/chat/completions`, {
    method: "POST",
    headers: inferHeaders,
    body: JSON.stringify(body),
  })
  if (!resp.ok) {
    throw new Error(`infer HTTP ${resp.status}: ${(await resp.text()).slice(0, 240)}`)
  }
  const data = (await resp.json()) as {
    choices?: Array<{ message?: { content?: string | null } }>
    usage?: { cost?: number }
  }
  inferCallCount += 1
  if (typeof data.usage?.cost === "number") {
    inferCostUsd += data.usage.cost
  }
  const content = data.choices?.[0]?.message?.content ?? ""
  if (opts.schema) {
    return JSON.parse(content)
  }
  return content
}

const createSemaphore = (limit: number) => {
  let active = 0
  const queue: Array<() => void> = []
  return async <T>(fn: () => Promise<T>): Promise<T> => {
    if (active >= limit) {
      await new Promise<void>((resolve) => queue.push(resolve))
    }
    active += 1
    try {
      return await fn()
    } finally {
      active -= 1
      queue.shift()?.()
    }
  }
}

const executeReadOnlySql = async (rawSql: string): Promise<Array<Record<string, unknown>>> => {
  if (!db) throw new Error("No corpus log database configured.")
  const trimmed = String(rawSql ?? "").trim()
  if (!/^(select|with|pragma)\b/i.test(trimmed)) {
    throw new Error("threads.query only allows read-only SELECT / WITH / PRAGMA queries.")
  }
  const { sql: finalSql, params } = await resolveSqlEmbeds(trimmed)
  const rows = params.length > 0 ? db.query(finalSql).all(...params) : db.query(finalSql).all()
  return rows.map((r) => stripBlobs(r) as Record<string, unknown>)
}

const syncReplStateToScratch = () => {
  if (!scratchDb) return
  const currentKeys = new Set(Object.keys(replState))
  const existingRows = scratchDb.query<{ key: string }, []>("SELECT key FROM state").all()
  for (const row of existingRows) {
    if (!currentKeys.has(row.key)) {
      scratchDb.query("DELETE FROM state WHERE key = ?").run(row.key)
    }
  }
  for (const [k, v] of Object.entries(replState)) {
    try {
      const serialized = JSON.stringify(v)
      if (serialized !== undefined) {
        scratchDb.query("INSERT OR REPLACE INTO state (key, value) VALUES (?, ?)").run(k, serialized)
      }
    } catch {
      // Non-serializable values remain in memory for the current process
    }
  }
}

const formatReplStateFooter = (): string => {
  const entries = Object.entries(replState)
  if (entries.length === 0) return ""
  const summary = entries
    .map(([k, v]) => {
      if (Array.isArray(v)) return `${k}(${v.length} items)`
      if (v && typeof v === "object") return `${k}(${Object.keys(v).length} keys)`
      if (typeof v === "string") return `${k}(${v.length} chars)`
      return `${k}(${typeof v})`
    })
    .join(", ")
  return `[state: ${summary}]`
}

const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor as new (
  ...args: string[]
) => (...fnArgs: unknown[]) => Promise<unknown>

const codeModeDef = defineLibrary({
  name: "codemode",
  toolNames: { execute: "execute" },
  description:
    "Run an async JavaScript snippet with `threads.query(sql)`, fast parallel `infer.run(prompt, options?)`, and persistent `state`.",
  methods: [
    Rpc.make("execute", {
      payload: Schema.Struct({
        code: Schema.String,
      }),
      success: Schema.String,
      error: Schema.String,
    })
      .annotate(
        MethodDescription,
        [
          "Execute an async JavaScript body with three bound objects:",
          "1. `threads`: `await threads.query(sql)` (read-only SQL over `sessions`, `events`, FTS5, `sqlite-vec` `embed('...')`, and `scratch.outputs`).",
          `2. \`infer\`: \`await infer.run(prompt, { schema?, system?, max_tokens? })\`: fast stateless 1-shot LLM call (${inferModel}, up to ${inferMaxCalls} calls per script, concurrency ${inferConcurrency}). Combine with \`Promise.all(...)\` to map/extract in parallel.`,
          "3. `state`: persistent JS object shared across `execute` calls in this episode (also synced to `scratch.state`). Store intermediate arrays/maps on `state` instead of printing them into context.",
          "Use `return <value>` to return structured results; `console.log(...)` output is also captured.",
        ].join("\n")
      )
      .annotate(MethodHints, { readOnlyHint: true }),
  ],
})

const codeModeLib = codeModeDef.implement({
  execute: ({ code }) =>
    Effect.tryPromise({
      try: async () => {
        stepCount += 1
        console.log(`  [step ${stepCount}] execute: ${code.replace(/\s+/g, " ").slice(0, 120)}`)
        const logs: string[] = []
        let localInferCalls = 0
        const sem = createSemaphore(inferConcurrency)
        const threadsApi = {
          query: async (arg: string | { sql: string }) => {
            const rawSql = typeof arg === "string" ? arg : arg?.sql
            return executeReadOnlySql(String(rawSql ?? ""))
          },
        }
        const inferApi = {
          run: async (
            arg1: string | { prompt: string; schema?: Record<string, unknown>; system?: string; max_tokens?: number },
            arg2?: { schema?: Record<string, unknown>; system?: string; max_tokens?: number }
          ) => {
            const opts = typeof arg1 === "string" ? { prompt: arg1, ...(arg2 ?? {}) } : arg1
            if (!opts?.prompt) throw new Error("infer.run requires a non-empty prompt.")
            localInferCalls += 1
            if (localInferCalls > inferMaxCalls) {
              throw new Error(`infer.run exceeded per-script call cap (${inferMaxCalls}).`)
            }
            return sem(() => runStatelessInfer(opts))
          },
        }
        const sandboxConsole = {
          log: (...args: unknown[]) =>
            logs.push(args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" ")),
          warn: (...args: unknown[]) =>
            logs.push(args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" ")),
          error: (...args: unknown[]) =>
            logs.push(args.map((a) => (typeof a === "string" ? a : JSON.stringify(a))).join(" ")),
        }
        const fn = new AsyncFunction("threads", "infer", "state", "console", code)
        const result = await Promise.race([
          fn(threadsApi, inferApi, replState, sandboxConsole),
          new Promise<never>((_, reject) =>
            setTimeout(() => reject(new Error(`execute timed out after ${codeTimeoutMs}ms`)), codeTimeoutMs)
          ),
        ])
        syncReplStateToScratch()
        const parts: string[] = []
        if (logs.length > 0) parts.push(`Logs:\n${logs.join("\n")}`)
        if (result !== undefined) {
          parts.push(typeof result === "string" ? result : JSON.stringify(result, null, 2))
        }
        const stateFooter = formatReplStateFooter()
        const fullText = [parts.join("\n\n") || "(undefined)", ...(stateFooter ? [stateFooter] : [])].join("\n\n")
        if (fullText.length <= codeOutputCharLimit) return fullText
        if (scratchDb) {
          scratchOutputSeq += 1
          const outId = `out_${scratchOutputSeq}`
          scratchDb
            .query("INSERT OR REPLACE INTO outputs (id, chars, content) VALUES (?, ?, ?)")
            .run(outId, fullText.length, fullText)
          return `${fullText.slice(0, codeOutputCharLimit)}\n\n[truncated: ${fullText.length} chars > ${codeOutputCharLimit} limit. Full output saved in scratch.outputs (id='${outId}'). Query/page it in execute via threads.query("SELECT substr(content, ${codeOutputCharLimit + 1}, ${codeOutputCharLimit}) FROM scratch.outputs WHERE id='${outId}'") or distill it with infer.run().]${stateFooter ? `\n${stateFooter}` : ""}`
        }
        return truncate(fullText, codeOutputCharLimit)
      },
      catch: (e) => `Code execution error: ${String(e)}`,
    }),
})

const v2MemoryMentalModel = isV2EventsDb
  ? [
      ...(enableCodeMode
        ? [
            "## Code Mode (`execute`)",
            "`execute` runs async JavaScript with three bound objects:",
            "### `threads`",
            "- `await threads.query(sql)`: read-only SQL over the event log of prior sessions (`t0000`..`t0799`, higher = more recent):",
            ...(hasSignalCols
              ? [
                  "  - `events(session_id, step, role, text, peak_nll, valence)`",
                  "    - `peak_nll`: max token negative log-likelihood from a forward pass (spikes on unexpected constraints, overrides, or non-obvious details; low on routine chatter).",
                  "    - `valence`: signed forward-pass approval/rejection activation (`> 0` user approved/accepted, `< 0` user rejected or pushed back, `0` neutral).",
                ]
              : ["  - `events(session_id, step, role, text)`"]),
            "  - `events_fts`: FTS5 over `text` (join on `rowid`; order by `bm25(events_fts)`).",
            ...(hasSqliteVec
              ? [
                  "  - `events_vec`: `sqlite-vec` cosine index (join on `rowid`; query with `WHERE v.embedding MATCH embed('...') AND k = 20 ORDER BY v.distance`).",
                ]
              : []),
            ...(hasSessionsTable
              ? [
                  hasSignalCols
                    ? "  - `sessions(session_id, num_steps, summary, max_peak_nll, net_valence)`: 2-3 sentence summary of every prior session."
                    : "  - `sessions(session_id, num_steps, summary)`: 2-3 sentence summary of every prior session.",
                  "  - `sessions_fts`: FTS5 over `summary` (join on `rowid`; order by `bm25(sessions_fts)`).",
                  ...(hasSqliteVec && hasSessionsVec
                    ? [
                        "  - `sessions_vec`: `sqlite-vec` cosine index over session summaries (join on `rowid`; query with `WHERE v.embedding MATCH embed('...') AND k = 20 ORDER BY v.distance`).",
                      ]
                    : []),
                ]
              : []),
            `  - \`scratch.outputs(id, chars, content)\`: spilled full outputs from truncated \`execute\` calls (inline cap ${codeOutputCharLimit} chars).`,
            "### `infer`",
            `- \`await infer.run(prompt, { schema? })\`: fast stateless 1-shot LLM call (${inferModel}, up to ${inferMaxCalls} per script, concurrency ${inferConcurrency}). Returns a string, or a parsed JS object when JSON \`schema\` is supplied. Combine with \`Promise.all\` to summarize or extract structured findings in parallel.`,
            "### `state`",
            "- `state`: persistent JS object shared across `execute` calls in this episode (synced to `scratch.state`). Store intermediate arrays/maps on `state` to avoid printing large data into context.",
            "## Memory Workflow",
            hasSignalCols
              ? "- Before editing files, mutating external state, or answering, run a thorough coarse-to-fine investigation in `execute`: shortlist candidate sessions via `sessions` / `sessions_fts` / `sessions_vec` and inspect relevant `role = 'user'` feedback (especially high `peak_nll` or non-zero `valence`) in `events`, storing intermediate results on `state`."
              : "- Before editing files, mutating external state, or answering, run a thorough coarse-to-fine investigation in `execute`: shortlist candidate sessions via `sessions` / `sessions_fts` / `sessions_vec` and inspect relevant `role = 'user'` feedback in `events`, storing intermediate results on `state`.",
            "- Do not rely on a single query: combine keyword, vector (`embed('...')`), and recent-session sweeps, and fan out `Promise.all` with `infer.run(prompt, { schema? })` over chunks of candidate sessions/events stored in `state` to extract both task-specific details and cross-repo standing user conventions.",
            "- Before finalizing, double-check your `state` findings to verify no standing user preference, workflow rule, or exclusion was missed.",
            "- FTS5 strips punctuation like leading dots, so use `events_vec` `embed(...)` or `LIKE` for dotted paths and exact identifiers.",
          ]
        : [
            "## Event Log",
            "Read-only SQLite event log of prior sessions (`t0000`..`t0799`, higher = more recent) via `log_query(sql)`, `log_search(query)`, and `log_vec_search(query)`:",
            ...(hasSignalCols
              ? [
                  "- `events(session_id, step, role, text, peak_nll, valence)`: `peak_nll` is max token negative log-likelihood from a forward pass (spikes on unexpected constraints or overrides); `valence` is signed forward-pass approval/rejection activation (`> 0` approved, `< 0` rejected, `0` neutral).",
                ]
              : ["- `events(session_id, step, role, text)`"]),
            "- `events_fts`: FTS5 over `text` (join on `rowid`; order by `bm25(events_fts)`).",
            ...(hasSqliteVec
              ? [
                  "- `events_vec`: `sqlite-vec` cosine index (join on `rowid`; query with `WHERE v.embedding MATCH embed('...') AND k = 20 ORDER BY v.distance`).",
                ]
              : []),
            ...(hasSessionsTable
              ? [
                  hasSignalCols
                    ? "- `sessions(session_id, num_steps, summary, max_peak_nll, net_valence)`: 2-3 sentence summary of every prior session."
                    : "- `sessions(session_id, num_steps, summary)`: 2-3 sentence summary of every prior session.",
                  "- `sessions_fts`: FTS5 over `summary` (join on `rowid`; order by `bm25(sessions_fts)`).",
                  ...(hasSqliteVec && hasSessionsVec
                    ? [
                        "- `sessions_vec`: `sqlite-vec` cosine index over session summaries (join on `rowid`; query with `WHERE v.embedding MATCH embed('...') AND k = 20 ORDER BY v.distance`).",
                      ]
                    : []),
                ]
              : []),
            "## Memory Workflow",
            hasSignalCols
              ? "- Before editing files, mutating external state, or answering, run a thorough coarse-to-fine investigation via `log_query`, `log_search`, and `log_vec_search`: shortlist candidate sessions via `sessions` / `sessions_fts` / `sessions_vec` and inspect relevant `role = 'user'` feedback (especially high `peak_nll` or non-zero `valence`) in `events`."
              : "- Before editing files, mutating external state, or answering, run a thorough coarse-to-fine investigation via `log_query`, `log_search`, and `log_vec_search`: shortlist candidate sessions via `sessions` / `sessions_fts` / `sessions_vec` and inspect relevant `role = 'user'` feedback in `events`.",
            "- Do not rely on a single query: combine keyword (`log_search`), vector (`log_vec_search` or `embed('...')`), and recent-session sweeps over candidate sessions and events to extract both task-specific details and cross-repo standing user conventions.",
            "- Before finalizing, double-check your findings to verify no standing user preference, workflow rule, or exclusion was missed.",
            "- FTS5 strips punctuation like leading dots, so use `events_vec` `embed(...)` or `LIKE` for dotted paths and exact identifiers.",
          ]),
    ]
  : []

const SOLVER_SYSTEM_PROMPT = [
  "You are an autonomous software and data engineering agent working in a Linux workspace.",
  enableCodeMode
    ? `You have workspace tools (\`bash\`, \`read\`, \`write\`, \`edit\`)${mcpServers.length > 0 ? ", MCP server tool (`mcp_call`)" : ""}, and Code Mode (\`execute\` with \`threads.query\`, \`infer.run\`, and persistent \`state\`).`
    : `You have workspace tools (\`bash\`, \`read\`, \`write\`, \`edit\`)${mcpServers.length > 0 ? ", MCP server tool (`mcp_call`)" : ""}${db ? `, and memory log tools (\`log_search\`, \`log_query\`${vecServerUrl ? ", `log_vec_search`" : ""})` : ""}.`,
  ...v2MemoryMentalModel,
  ...(db && memoryIndexText
    ? [
        isV2EventsDb
          ? "A memory index of prior session threads is attached below. You may consult it and inspect relevant sessions."
          : "A memory index of prior session threads is attached below. You may consult it and inspect relevant sessions with `log_query(sql)` (read-only SQL over `steps`, `steps_fts`, `sessions`, `surprise_events`, `memory_index`) or `log_search(query, session_id?)`.",
      ]
    : []),
  "Verify your final files and outputs in the workspace before finishing.",
  ...(mcpCatalogText ? ["", mcpCatalogText] : []),
  ...(autoRecallText ? ["", autoRecallText] : []),
  ...(memoryIndexText ? ["", memoryIndexText] : []),
].join("\n")

const solverActor = Actor.make(
  "tardigrade-fm-solver",
  Effect.gen(function* () {
    const libs = [
      workspace,
      ...(mcpServers.length > 0 ? [mcpLib] : []),
      ...(enableCodeMode ? [codeModeLib] : [...(db ? [logLib] : []), ...(vecServerUrl ? [vecLib] : [])]),
    ]
    const tools = yield* Agent.tools(libs)
    const context = yield* Agent.compact(Agent.messages, {
      triggerRatio: compactTriggerRatio,
      retainRatio: compactRetainRatio,
    })
    return yield* Agent.make({ system: SOLVER_SYSTEM_PROMPT, tools, context })
  })
)

const protocol =
  provider === "openai"
    ? "openai-responses"
    : provider === "anthropic"
      ? "anthropic-messages"
      : "openai-chat-completions"
const lock = modelLockService(
  modelLockOf({
    schema: 2,
    providers: { [provider]: { protocol, baseUrl, env: [] } },
    models: [{ provider, model_id: modelId, contextWindowTokens: contextWindow, maxOutputTokens: maxTokens }],
  }),
  { allow: "*", default: { provider, model_id: modelId } }
)

const ALLOWED_ANTHROPIC_STOP_REASONS = new Set([
  "end_turn",
  "max_tokens",
  "stop_sequence",
  "tool_use",
  "pause_turn",
  "compaction",
  "refusal",
  "model_context_window_exceeded",
])

let sawContentFilter = false

const sanitizeAnthropicSseLine = (line: string): string => {
  if (!line.startsWith("data:") || !line.includes("stop_reason")) return line
  const raw = line.slice(5).trim()
  if (!raw || raw === "[DONE]") return line
  try {
    const obj = JSON.parse(raw)
    let changed = false
    for (const target of [obj?.delta, obj?.message]) {
      if (target && typeof target === "object" && "stop_reason" in target) {
        const sr = target.stop_reason
        if (sr !== null && sr !== undefined && !ALLOWED_ANTHROPIC_STOP_REASONS.has(sr)) {
          console.log(`[tardigrade-fm-solver] Normalized unexpected Anthropic stop_reason=${JSON.stringify(sr)}`)
          if (sr === "content_filter") sawContentFilter = true
          target.stop_reason = sr === "" ? null : "end_turn"
          changed = true
        }
      }
    }
    return changed ? `data: ${JSON.stringify(obj)}` : line
  } catch {
    return line
  }
}

const anthropicSafeFetch: typeof globalThis.fetch = async (input, init) => {
  const resp = await globalThis.fetch(input, init)
  const ctype = resp.headers.get("content-type") ?? ""
  if (!resp.body || !ctype.includes("text/event-stream")) return resp
  const decoder = new TextDecoder()
  const encoder = new TextEncoder()
  let buf = ""
  const transformed = resp.body.pipeThrough(
    new TransformStream<Uint8Array, Uint8Array>({
      transform(chunk, controller) {
        buf += decoder.decode(chunk, { stream: true })
        const lines = buf.split("\n")
        buf = lines.pop() ?? ""
        if (lines.length > 0) {
          controller.enqueue(encoder.encode(lines.map(sanitizeAnthropicSseLine).join("\n") + "\n"))
        }
      },
      flush(controller) {
        if (buf.length > 0) {
          controller.enqueue(encoder.encode(sanitizeAnthropicSseLine(buf)))
        }
      },
    })
  )
  return new Response(transformed, { status: resp.status, statusText: resp.statusText, headers: resp.headers })
}

const httpClientLayer =
  provider === "anthropic"
    ? FetchHttpClient.layer.pipe(Layer.provide(Layer.succeed(FetchHttpClient.Fetch, anthropicSafeFetch)))
    : FetchHttpClient.layer

const streamTimeout = { firstChunkMs: inferenceTimeoutMs, idleMs: inferenceTimeoutMs }

const inf = (
  provider === "openai"
    ? inferenceLayer({
        provider: "openai",
        endpoint: baseUrl,
        timeout: streamTimeout,
        client: { apiUrl: baseUrl, apiKey: Redacted.make(apiKey) },
        model: {
          model: modelId,
          config: {
            store: false,
            max_output_tokens: maxTokens,
            ...(reasoningEffort
              ? { reasoning: { effort: reasoningEffort as "low" | "medium" | "high" | "xhigh" } }
              : {}),
          },
        },
      })
    : provider === "anthropic"
      ? inferenceLayer({
          provider: "anthropic",
          endpoint: baseUrl,
          maxOutputTokens: maxTokens,
          timeout: streamTimeout,
          client: {
            apiUrl: baseUrl,
            apiKey: Redacted.make(apiKey),
            ...(authHeader
              ? {
                  transformClient: (http: HttpClient.HttpClient) =>
                    http.pipe(HttpClient.mapRequest(HttpClientRequest.setHeader(authHeader, apiKey))),
                }
              : {}),
          },
          model: {
            model: modelId,
            config: {
              max_tokens: maxTokens,
              ...(reasoningEffort
                ? {
                    thinking: { type: "adaptive" as const },
                    output_config: { effort: reasoningEffort as any },
                  }
                : {}),
            } as any,
          },
          unvalidatedConfig: Boolean(reasoningEffort),
        })
      : provider === "openrouter"
        ? inferenceLayer({
            provider: "openrouter",
            endpoint: baseUrl,
            timeout: streamTimeout,
            client: { apiUrl: baseUrl, apiKey: Redacted.make(apiKey) },
            model: {
              model: modelId,
              config: {
                max_tokens: maxTokens,
                ...(reasoningEffort
                  ? { reasoning: { effort: reasoningEffort as "low" | "medium" | "high" | "xhigh" | "max" } }
                  : {}),
              },
            },
          })
        : inferenceLayer({
            provider: "openai-compat",
            endpoint: baseUrl,
            maxOutputTokens: maxTokens,
            timeout: streamTimeout,
            client: {
              apiUrl: baseUrl,
              apiKey: Redacted.make(apiKey),
              ...(authHeader
                ? {
                    transformClient: (http: HttpClient.HttpClient) =>
                      http.pipe(HttpClient.mapRequest(HttpClientRequest.setHeader(authHeader, apiKey))),
                  }
                : {}),
            },
            model: {
              model: modelId,
              config: {
                max_tokens: maxTokens,
                ...(reasoningEffort ? { reasoning_effort: reasoningEffort as any } : { temperature: 0 }),
              },
            },
            unvalidatedConfig: Boolean(reasoningEffort),
          })
).pipe(Layer.provide(httpClientLayer))

const lockLayer = Layer.succeed(ModelLock, lock)
const modelRuntime = modelServices({ timeoutMs: inferenceTimeoutMs }).pipe(
  Layer.provide(
    Layer.mergeAll(
      lockLayer,
      inf,
      Layer.effect(
        ModelSelection,
        Effect.map(BindingSettings, (settings) => ({ settings: () => Effect.succeed(settings) }))
      ).pipe(Layer.provide(inf))
    )
  )
)

const runtimeLayer = Layer.mergeAll(
  modelInfo.pipe(Layer.provide(lockLayer)),
  modelActs.pipe(Layer.provide(modelRuntime))
)

const journalDir = `${outDir}/journal`
mkdirSync(journalDir, { recursive: true })
const runtime = await Effect.runPromise(host(solverActor, { storage: journalDir, layer: runtimeLayer }))

const t0 = Date.now()
try {
  const thread = await Effect.runPromise(runtime.allocateRootThread({ instance: "solver", name: "fm" }))
  const readMethodState = (id: string) =>
    Effect.runPromise(thread.methodState("message", id).pipe(Effect.catch(() => Effect.succeed(undefined))))
  const existing = await readMethodState(turnId)
  let resumed = existing !== undefined
  let activeTurnId = turnId
  console.log(
    `[tardigrade-fm-solver] model=${modelId} target=${container ? `docker:${container}` : cwd} index_chars=${memoryIndexText.length} db=${db ? dbPath : "none"} turn=${turnId} existing=${existing?.status ?? "none"}`
  )
  let res: { status: string; output?: { text?: unknown } }
  if (existing?.status === "completed") {
    res = existing
  } else if (existing?.status === "pending") {
    console.log(`[tardigrade-fm-solver] Resuming in-flight durable turn '${turnId}' from journal...`)
    res = await Effect.runPromise(thread.result("message", turnId))
  } else if (existing === undefined) {
    await Effect.runPromise(thread.invoke("message", { text: instruction }, { id: turnId }))
    res = await Effect.runPromise(thread.result("message", turnId))
  } else {
    res = existing
  }

  const needsContinue = () =>
    res.status !== "completed" || (sawContentFilter && String(res.output?.text ?? "").trim().length < 200)

  for (let attempt = 1; needsContinue() && attempt <= maxResumeAttempts; attempt++) {
    const wasContentFilter = sawContentFilter
    sawContentFilter = false
    activeTurnId = `${turnId}-resume-${attempt}`
    const resumeExisting = await readMethodState(activeTurnId)
    if (resumeExisting?.status === "completed") {
      res = resumeExisting
      resumed = true
      break
    }
    resumed = true
    if (resumeExisting?.status === "pending") {
      console.log(`[tardigrade-fm-solver] Resuming in-flight continuation turn '${activeTurnId}'...`)
      res = await Effect.runPromise(thread.result("message", activeTurnId))
    } else if (resumeExisting === undefined) {
      const reason = wasContentFilter ? "content_filter" : `status=${res.status}`
      console.log(
        `[tardigrade-fm-solver] Prior turn ended early (${reason}); continuing on same durable thread (${activeTurnId})...`
      )
      await Effect.runPromise(
        thread.invoke(
          "message",
          {
            text: wasContentFilter
              ? "Your previous response was cut off mid-stream by a transient provider content filter before you finished. Continue from where you left off and complete the task."
              : "Your previous turn was interrupted before completion. Continue from where you left off and finish the task.",
          },
          { id: activeTurnId }
        )
      )
      res = await Effect.runPromise(thread.result("message", activeTurnId))
    } else {
      res = resumeExisting
    }
  }

  const elapsedSec = Math.round((Date.now() - t0) / 100) / 10
  const outputText = res.status === "completed" ? String(res.output?.text ?? "") : `status=${res.status}`
  const records = await Effect.runPromise(thread.records())
  let llmCalls = 0
  let totalInputTokens = 0
  let totalCacheReadTokens = 0
  let totalCacheWriteTokens = 0
  let totalOutputTokens = 0
  for (const rec of records) {
    const ev = rec.event as { type?: string; usage?: { input?: number; output?: number; cacheRead?: number; cacheWrite?: number } }
    if (ev.type === "ModelReturned" && ev.usage) {
      llmCalls += 1
      totalInputTokens += Number(ev.usage.input ?? 0)
      totalOutputTokens += Number(ev.usage.output ?? 0)
      totalCacheReadTokens += Number(ev.usage.cacheRead ?? 0)
      totalCacheWriteTokens += Number(ev.usage.cacheWrite ?? 0)
    }
  }
  const uncachedInputTokens = Math.max(0, totalInputTokens - totalCacheReadTokens - totalCacheWriteTokens)
  const costUsd =
    Math.round(
      ((uncachedInputTokens * priceInputPerM +
        totalCacheWriteTokens * priceCacheWritePerM +
        totalCacheReadTokens * priceCacheReadPerM +
        totalOutputTokens * priceOutputPerM) /
        1_000_000) *
        10_000
    ) / 10_000
  writeFileSync(
    `${outDir}/result.json`,
    JSON.stringify(
      {
        status: res.status,
        turn_id: activeTurnId,
        resumed,
        steps: stepCount,
        llm_calls: llmCalls,
        usage: {
          input_tokens: totalInputTokens,
          uncached_input_tokens: uncachedInputTokens,
          cache_read_tokens: totalCacheReadTokens,
          cache_write_tokens: totalCacheWriteTokens,
          output_tokens: totalOutputTokens,
          cost_usd: costUsd,
        },
        infer_calls: inferCallCount,
        infer_cost_usd: inferCostUsd,
        elapsed_sec: elapsedSec,
        base_url: baseUrl,
        model: modelId,
        index_file: indexFile,
        db_path: dbPath,
        target: container ? `docker:${container}` : cwd,
        output: outputText,
      },
      null,
      2
    ) + "\n",
    "utf-8"
  )
  console.log(
    `[tardigrade-fm-solver] Done in ${elapsedSec}s (status=${res.status}, turn=${activeTurnId}, resumed=${resumed}, steps=${stepCount}, calls=${llmCalls}, cost=$${costUsd.toFixed(4)}).`
  )
  console.log(outputText.slice(0, 600))
} finally {
  scratchDb?.close()
  db?.close()
  await Effect.runPromise(runtime.close)
}
