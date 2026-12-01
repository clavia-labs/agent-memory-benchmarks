/**
 * LongMemEval V1 (S / M) multi-session raw-log Tardigrade runner.
 *
 * Each past conversation session is written into its own SQLite DB
 * (`sessions/<session_id>.sqlite`), then synced via deterministic watermarks
 * into a global cross-session FTS5 + SQL index (`index.sqlite`) at $0 LLM cost.
 * At query time, a fresh Tardigrade agent (empty message context) answers using
 * only `multiSessionLog` (`sessions_list`, `sessions_search`, `sessions_read`,
 * `sessions_query`).
 */

import { actorContext } from "@clavia/tardigrade-agent/actor/context"
import { agentMethods } from "@clavia/tardigrade-agent/actor/methods"
import { compact, infer, messages, tools as libraryTools } from "@clavia/tardigrade-agent/atoms"
import { liveModelServices, modelActs, modelInfo } from "@clavia/tardigrade-agent/services/model"
import { libraryServices } from "@clavia/tardigrade-agent/services/tools"
import { Actor, atom } from "@clavia/tardigrade-core"
import { ModelLock, modelLockService, type ModelLockData } from "@clavia/tardigrade-model/lock"
import { createBunHost } from "@clavia/tardigrade-platform/bun"
import { Database } from "bun:sqlite"
import { Cause, Effect, Exit, Layer } from "effect"
import { execSync } from "node:child_process"
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs"
import { join, resolve } from "node:path"
import {
  multiSessionLog,
  multiSessionLogLayer,
  syncSessionsToGlobalIndex,
  writeSessionDb,
} from "../../lib/sessions"

interface LmeTurn {
  readonly role: string
  readonly content: string
}

interface LmeItem {
  readonly question_id: string
  readonly question_type: string
  readonly question: string
  readonly question_date: string
  readonly answer: string | number
  readonly haystack_dates: readonly string[]
  readonly haystack_session_ids: readonly string[]
  readonly haystack_sessions: readonly (readonly LmeTurn[])[]
}

interface UsageCall {
  readonly callId: string
  readonly turnId?: string
  readonly input: number | null
  readonly output: number | null
  readonly cacheRead: number | null
  readonly cacheWrite: number | null
  readonly usd: number | null
}

const MODEL_PRICING: Record<string, { readonly inputPerM: number; readonly cachedPerM: number; readonly outputPerM: number }> = {
  "gpt-6-luna": { inputPerM: 0.1, cachedPerM: 0.01, outputPerM: 0.5 },
  "gpt-5.6-luna": { inputPerM: 0.2, cachedPerM: 0.02, outputPerM: 1.2 },
  "gpt-6.1-terra": { inputPerM: 1.0, cachedPerM: 0.05, outputPerM: 5.0 },
  "gpt-6.1-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
  "gpt-6.2-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
  "gpt-5.4": { inputPerM: 2.5, cachedPerM: 0.25, outputPerM: 15.0 },
}

const SYSTEM_PROMPT = [
  "You are answering a question about a user's past conversation history.",
  "Each past session is stored verbatim in its own SQLite log and synced into a cross-session index.",
  "Use sessions_search (FTS5), sessions_read (read turns from a session DB), sessions_list (chronological session overview), and sessions_query (read-only SQL over sessions and turns) to find the exact evidence.",
  "For multi-session, temporal, or knowledge-update questions, check session dates and verify whether later sessions updated earlier facts.",
  "Answer concisely and directly. If the logs do not contain enough information to answer, say so clearly.",
].join("\n")

function estimateUsd(model: string, input: number, cacheRead: number, output: number): number | null {
  const tier = MODEL_PRICING[model]
  if (!tier) return null
  const uncached = Math.max(0, input - cacheRead)
  return (uncached * tier.inputPerM + cacheRead * tier.cachedPerM + output * tier.outputPerM) / 1_000_000
}

function parseArgs(argv: readonly string[]) {
  const get = (flag: string): string | undefined => {
    const idx = argv.indexOf(flag)
    return idx >= 0 ? argv[idx + 1] : undefined
  }
  const split = (get("--split") ?? "s") as "s" | "m"
  const defaultDataset = split === "m"
    ? `${process.env.HOME}/datasets/longmemeval-v1/m_items`
    : `${process.env.HOME}/datasets/longmemeval-v1/longmemeval_s_cleaned.json`
  return {
    split,
    dataset: resolve(get("--dataset") ?? defaultDataset),
    model: get("--model") ?? "gpt-6-luna",
    reasoningEffort: get("--reasoning-effort") ?? "high",
    concurrency: get("--concurrency") ? Number(get("--concurrency")) : 8,
    limit: get("--limit") ? Number(get("--limit")) : undefined,
    offset: get("--offset") ? Number(get("--offset")) : 0,
    out: resolve(get("--out") ?? `runs/longmemeval_v1_${split}_multisession_${new Date().toISOString().slice(0, 10).replace(/-/g, "")}`),
  }
}

function gitHead(cwd: string): string {
  try {
    return execSync("git rev-parse HEAD", { cwd, encoding: "utf-8" }).trim()
  } catch {
    return "unknown"
  }
}

function loadItemEntries(datasetPath: string, offset: number, limit?: number): readonly (() => LmeItem)[] {
  const st = statSync(datasetPath)
  if (st.isDirectory()) {
    const files = readdirSync(datasetPath).filter(f => f.endsWith(".json")).sort()
    const sliced = limit !== undefined ? files.slice(offset, offset + limit) : files.slice(offset)
    return sliced.map(file => () => JSON.parse(readFileSync(join(datasetPath, file), "utf-8")) as LmeItem)
  }
  const allItems = JSON.parse(readFileSync(datasetPath, "utf-8")) as LmeItem[]
  const sliced = limit !== undefined ? allItems.slice(offset, offset + limit) : allItems.slice(offset)
  return sliced.map(item => () => item)
}

function makeServices(modelId: string, reasoningEffort: string, apiKey: string, sessionsDir: string, indexPath: string) {
  const definitions: ModelLockData = {
    schema: 2,
    providers: {
      openai: { protocol: "openai-responses", baseUrl: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1", env: ["OPENAI_API_KEY"] },
    },
    models: [
      {
        provider: "openai",
        model_id: modelId,
        contextWindowTokens: 1_050_000,
        maxOutputTokens: 16_384,
        toolCall: true,
        structuredOutput: true,
        inputModalities: ["text"],
        outputModalities: ["text"],
        options: { reasoning: { effort: reasoningEffort } },
        source: "local-bench",
      },
    ],
  }
  const policy = {
    default: { provider: "openai", model_id: modelId },
    allow: [{ provider: "openai", model_ids: [modelId] }],
  }
  const lock = Layer.succeed(ModelLock, modelLockService(definitions, policy))
  const live = liveModelServices({
    credentials: { OPENAI_API_KEY: apiKey },
    timeoutMs: 180_000,
  }).pipe(Layer.provideMerge(lock))

  const toolsLayer = libraryServices([multiSessionLog]).pipe(
    Layer.provide(multiSessionLogLayer(sessionsDir, indexPath)),
  )
  return Layer.mergeAll(modelInfo, modelActs, toolsLayer).pipe(Layer.provide(live))
}

function makeActor() {
  return Actor.make("lme-v1-multisession", Effect.gen(function* () {
    const system = atom(SYSTEM_PROMPT)
    const tools = yield* libraryTools()
    const context = yield* compact(messages)
    const agent = yield* infer(get => ({
      system: get(system),
      tools: get(tools),
      context: get(context),
    }))
    return { atom: agent, methods: agentMethods }
  }))
}

function findSqliteFiles(dir: string): string[] {
  const found: string[] = []
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) found.push(...findSqliteFiles(full))
    else if (entry.name.endsWith(".sqlite") || entry.name.endsWith(".db")) found.push(full)
  }
  return found
}

function readUsageFromStorage(storageDir: string, modelId: string): UsageCall[] {
  const calls: UsageCall[] = []
  for (const file of findSqliteFiles(storageDir)) {
    const db = new Database(file, { readonly: true })
    try {
      const hasTable = db.query("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experimental_events'").get()
      if (!hasTable) continue
      const rows = db.query("SELECT event FROM experimental_events ORDER BY seq").all() as { event: string }[]
      for (const row of rows) {
        const parsed = JSON.parse(row.event)
        const evt = parsed?.event ?? parsed
        if (evt?.type === "ModelReturned") {
          const input = evt.usage?.input ?? null
          const output = evt.usage?.output ?? null
          const cacheRead = evt.usage?.cacheRead ?? null
          const cacheWrite = evt.usage?.cacheWrite ?? null
          const usd = evt.usage?.usd ?? (input !== null && output !== null ? estimateUsd(modelId, input, cacheRead ?? 0, output) : null)
          calls.push({
            callId: evt.callId,
            ...(evt.turnId === undefined ? {} : { turnId: evt.turnId }),
            input,
            output,
            cacheRead,
            cacheWrite,
            usd,
          })
        }
      }
    } finally {
      db.close()
    }
  }
  return calls
}

async function runItem(
  item: LmeItem,
  modelId: string,
  reasoningEffort: string,
  apiKey: string,
  storageRoot: string,
) {
  const itemRoot = join(storageRoot, item.question_id)
  const sessionsDir = join(itemRoot, "sessions")
  const indexPath = join(itemRoot, "index.sqlite")
  const threadStorage = join(itemRoot, "thread")
  mkdirSync(sessionsDir, { recursive: true })

  const ingestStart = Date.now()
  const seenSessionIds = new Set<string>()
  for (let i = 0; i < item.haystack_sessions.length; i++) {
    const rawId = item.haystack_session_ids[i] ?? `session_${i + 1}`
    const sessionId = seenSessionIds.has(rawId) ? `${rawId}__${i + 1}` : rawId
    seenSessionIds.add(sessionId)
    writeSessionDb(sessionsDir, {
      sessionIndex: i + 1,
      sessionId,
      date: item.haystack_dates[i] ?? "unknown",
      turns: item.haystack_sessions[i] ?? [],
    })
  }
  const ingestMs = Date.now() - ingestStart

  const syncStart = Date.now()
  const synced = syncSessionsToGlobalIndex(sessionsDir, indexPath)
  const syncMs = Date.now() - syncStart

  const services = makeServices(modelId, reasoningEffort, apiKey, sessionsDir, indexPath)
  const actor = makeActor()
  const userPrompt = `Current date: ${item.question_date}\n\nQuestion: ${item.question}`

  const queryStart = Date.now()
  const program = Effect.scoped(Effect.gen(function* () {
    const host = yield* Effect.acquireRelease(
      createBunHost({ actor, actorContext, storage: threadStorage, services: () => services }),
      host => host.close.pipe(Effect.orDie),
    )
    const thread = yield* host.allocateRootThread({ instance: item.question_id, name: "main" })
    const reply = yield* thread.methods.message({ text: userPrompt }, { id: "q1" })
    yield* thread.wait
    return { hypothesis: reply.text }
  }))

  const exit = await Effect.runPromiseExit(program)
  if (Exit.isFailure(exit)) {
    throw new Error(Cause.pretty(exit.cause))
  }
  const queryMs = Date.now() - queryStart
  const calls = readUsageFromStorage(threadStorage, modelId)
  const totals = calls.reduce(
    (acc, c) => ({
      input: acc.input + (c.input ?? 0),
      output: acc.output + (c.output ?? 0),
      cacheRead: acc.cacheRead + (c.cacheRead ?? 0),
      cacheWrite: acc.cacheWrite + (c.cacheWrite ?? 0),
      usd: acc.usd + (c.usd ?? 0),
      modelCalls: acc.modelCalls + 1,
    }),
    { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, usd: 0, modelCalls: 0 },
  )
  return { ...exit.value, ingestMs, syncMs, synced, queryMs, calls, totals }
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const apiKey = process.env.OPENAI_API_KEY
  if (!apiKey) throw new Error("Set OPENAI_API_KEY.")

  const loaders = loadItemEntries(args.dataset, args.offset, args.limit)
  const runsDir = join(args.out, "runs")
  const storageDir = join(args.out, "storage")
  mkdirSync(runsDir, { recursive: true })
  mkdirSync(storageDir, { recursive: true })

  const manifest = {
    benchmark: `longmemeval_v1_${args.split}`,
    mode: "tardigrade_multisession_global_sync",
    provider: "openai",
    model: args.model,
    reasoningEffort: args.reasoningEffort,
    concurrency: args.concurrency,
    dataset: args.dataset,
    offset: args.offset,
    count: loaders.length,
    tardigradeSha: gitHead(process.env.TARDIGRADE_DIR ?? resolve(import.meta.dir, "../../vendor/tardigrade")),
    benchRepoSha: gitHead(resolve(import.meta.dir, "../..")),
    startedAt: new Date().toISOString(),
  }
  writeFileSync(join(args.out, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n")

  let cursor = 0
  let completed = 0
  let errors = 0

  async function worker() {
    while (true) {
      const idx = cursor++
      if (idx >= loaders.length) return
      const item = loaders[idx]!()
      const outPath = join(runsDir, `${item.question_id}.json`)
      if (existsSync(outPath)) {
        completed++
        continue
      }
      let lastErr: unknown
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          const result = await runItem(item, args.model, args.reasoningEffort, apiKey, storageDir)
          const record = {
            question_id: item.question_id,
            question_type: item.question_type,
            question_date: item.question_date,
            question: item.question,
            answer: item.answer,
            hypothesis: result.hypothesis,
            session_count: item.haystack_sessions.length,
            synced_sessions: result.synced.syncedSessions,
            synced_turns: result.synced.syncedTurns,
            ingest_ms: result.ingestMs,
            sync_ms: result.syncMs,
            query_ms: result.queryMs,
            totals: result.totals,
            all_calls: result.calls,
          }
          writeFileSync(outPath, JSON.stringify(record, null, 2) + "\n")
          lastErr = undefined
          break
        } catch (err) {
          lastErr = err
          await new Promise(r => setTimeout(r, 1000 * (2 ** attempt)))
        }
      }
      if (lastErr !== undefined) {
        errors++
        console.error(`[ERROR] ${item.question_id}: ${lastErr instanceof Error ? lastErr.message : String(lastErr)}`)
      }
      completed++
      if (completed % 25 === 0 || completed === loaders.length) {
        console.log(`[v1-${args.split} multisession | ${args.model}] ${completed}/${loaders.length} done (errors=${errors})`)
      }
    }
  }

  await Promise.all(Array.from({ length: Math.min(args.concurrency, loaders.length) }, () => worker()))

  let totalInput = 0
  let totalOutput = 0
  let totalCacheRead = 0
  let totalCacheWrite = 0
  let totalUsd = 0
  let totalCalls = 0
  for (const file of readdirSync(runsDir).filter(f => f.endsWith(".json"))) {
    const rec = JSON.parse(readFileSync(join(runsDir, file), "utf-8"))
    const t = rec.totals
    if (t) {
      totalInput += t.input ?? 0
      totalOutput += t.output ?? 0
      totalCacheRead += t.cacheRead ?? 0
      totalCacheWrite += t.cacheWrite ?? 0
      totalUsd += t.usd ?? 0
      totalCalls += t.modelCalls ?? 0
    }
  }

  const summary = {
    ...manifest,
    finishedAt: new Date().toISOString(),
    completed,
    errors,
    totals: {
      input: totalInput,
      output: totalOutput,
      cacheRead: totalCacheRead,
      cacheWrite: totalCacheWrite,
      usd: totalUsd,
      modelCalls: totalCalls,
    },
  }
  writeFileSync(join(args.out, "summary.json"), JSON.stringify(summary, null, 2) + "\n")
  console.log(`\nSaved audit trail to ${args.out} (usd=$${totalUsd.toFixed(2)}, calls=${totalCalls}, errors=${errors})`)
}

if (import.meta.main) {
  await main()
}
