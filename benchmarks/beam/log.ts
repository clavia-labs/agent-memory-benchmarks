/**
 * BEAM-10M stock Tardigrade `log` runner.
 *
 * Stores each ~10M-token conversation (~20K turns) as declaration-backed
 * `TurnLog` events in a base Tardigrade SQLite thread journal ($0 LLM cost),
 * then answers each probing question in a fresh session (empty message context)
 * using only Tardigrade's stock `log` library (`log_describe`, `log_search`,
 * `log_query`).
 */

import { actorContext, ToolCatalog } from "@clavia/tardigrade-agent/actor/context"
import { mergeAgentMethods } from "@clavia/tardigrade-agent/actor/methods"
import { compact, infer, messages, tools as libraryTools } from "@clavia/tardigrade-agent/atoms"
import { ExecuteTool } from "@clavia/tardigrade-agent/contracts/acts"
import { liveModelServices, modelActs, modelInfo } from "@clavia/tardigrade-agent/services/model"
import { libraryCatalog, libraryServices } from "@clavia/tardigrade-agent/services/tools"
import { Actor, actorMethod, atom, event } from "@clavia/tardigrade-core"
import { log } from "@clavia/tardigrade-libraries"
import { ModelLock, modelLockService, type ModelLockData } from "@clavia/tardigrade-model/lock"
import { createBunHost, journal } from "@clavia/tardigrade-platform/bun"
import { Database } from "bun:sqlite"
import { Cause, Effect, Exit, Layer, Schema } from "effect"
import { execSync } from "node:child_process"
import { cpSync, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs"
import { join, resolve } from "node:path"

interface BeamTurn {
  readonly seq: number
  readonly plan: string
  readonly batch: number | null
  readonly timeAnchor: string
  readonly role: string
  readonly content: string
}

interface BeamQuestion {
  readonly qid: string
  readonly category: string
  readonly question: string
  readonly ideal_response?: string
  readonly ideal_answer?: string
  readonly ideal_summary?: string
  readonly expected_compliance?: string
  readonly answer?: string
  readonly rubric?: unknown
  readonly difficulty?: string
}

function resolveReference(q: BeamQuestion): string {
  return String(
    q.ideal_response ?? q.ideal_answer ?? q.ideal_summary ?? q.expected_compliance ?? q.answer ?? "",
  )
}

interface BeamConversation {
  readonly conversation_id: string
  readonly turns: readonly BeamTurn[]
  readonly questions: readonly BeamQuestion[]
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

type ProviderKind = "openai" | "openrouter" | "vercel"

const MODEL_PRICING: Record<string, { readonly inputPerM: number; readonly cachedPerM: number; readonly outputPerM: number }> = {
  "gpt-6-luna": { inputPerM: 0.1, cachedPerM: 0.01, outputPerM: 0.5 },
  "gpt-5.6-luna": { inputPerM: 0.2, cachedPerM: 0.02, outputPerM: 1.2 },
  "gpt-6.1-terra": { inputPerM: 1.0, cachedPerM: 0.05, outputPerM: 5.0 },
  "gpt-6.1-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
  "gpt-6.2-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
  "anthropic/claude-sonnet-5.5": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
}

const SYSTEM_PROMPT = [
  "You are answering a question about a long-term conversation history (~10M tokens).",
  "All turns are stored verbatim as `TurnLog` events (`{ seq, plan, batch, timeAnchor, role, content }`) in your thread event log.",
  "Use the stock log tools (`log_search`, `log_query`, `log_describe`) to search and read relevant turns before answering.",
  "Check `timeAnchor` and `seq` carefully for temporal ordering, contradictions, or updated facts.",
  "If the conversation log does not contain enough information to answer, clearly state that it is not mentioned.",
  "Answer concisely and directly.",
].join("\n")

const SYSTEM_PROMPT_V2 = [
  "You are answering a question about a long-term conversation history.",
  "All turns are stored verbatim as `TurnLog` events (`{ seq, plan, batch, timeAnchor, role, content }`) in your thread event log.",
  "Use the stock log tools (`log_describe`, `log_search`, `log_query`) to search and read relevant turns before answering.",
  "Follow these retrieval and answering rules:",
  "1. Check for standing user instructions or formatting preferences: also search for terms like `always`, `prefer`, `format`, `instruction`, `never`, or `from now on` (especially `role = 'user'`), and strictly obey any formatting or style rules in your final response.",
  "2. Check for updates and contradictions across the entire log: query with `seq` ordering (`ORDER BY seq DESC` and `ORDER BY seq ASC`) so you see both the earliest mention and the latest update. Explicitly search for negative statements (`never`, `haven't`, `not`, `no`) by the user; if the user made contradictory statements at different times, explicitly state both conflicting statements and ask the user to clarify which is correct.",
  "3. Distinguish user facts from assistant examples: verify what the user (`role = 'user'`) actually stated, decided, used, or measured, and do not confuse illustrative code, sample values, or suggestions from the assistant (`role = 'assistant'`) with the user's actual choices or actions.",
  "4. For broad summaries or event-ordering questions: inspect turns across the full `seq` / `batch` / `plan` timeline rather than relying on a single keyword hit.",
  "5. Abstention: if the user's conversation log does not actually contain the requested fact or action, clearly state that it is not mentioned instead of guessing or extrapolating.",
  "Check `timeAnchor` and `seq` carefully for dates and ordering. Match answer length to the question: be concise for direct fact questions, and thorough with specific chronological stages, tools, and details for summary questions.",
].join("\n")

const TurnInput = Schema.Struct({
  seq: Schema.Int,
  plan: Schema.String,
  batch: Schema.Int,
  timeAnchor: Schema.String,
  role: Schema.String,
  content: Schema.String,
})

const TurnLog = event({
  type: "TurnLog",
  seq: Schema.Int,
  plan: Schema.String,
  batch: Schema.Int,
  timeAnchor: Schema.String,
  role: Schema.String,
  content: Schema.String,
})

const RecordedOutput = Schema.Struct({ ok: Schema.Boolean })

const LOG_POLICY = {
  maxResults: 30,
  maxScanEvents: 1_000,
  maxRecordChars: 32_768,
  maxSamples: 2,
  maxQueryChars: 8_192,
  maxSnippetTokens: 32,
} as const

const SEARCH_INDEX_POLICY = {
  maxIndexEvents: 50_000,
  tokenizer: "porter unicode61" as const,
}

const LOG_QUERY_POLICY = {
  maxReadBytes: 128_000_000,
  maxResultBytes: 128_000,
}

function makeLogActor(systemPrompt: string) {
  const methods = mergeAgentMethods({
    recordTurn: actorMethod({
      inputSchema: TurnInput,
      outputSchema: RecordedOutput,
      onReceive: TurnLog.from(input => ({
        seq: input.seq,
        plan: input.plan,
        batch: input.batch,
        timeAnchor: input.timeAnchor,
        role: input.role,
        content: input.content,
      })),
      result: () => ({ status: "completed" as const, output: { ok: true } }),
    }),
  })
  return Actor.make("beam-log", Effect.gen(function* () {
    const system = atom(systemPrompt)
    const tools = yield* libraryTools()
    const context = yield* compact(messages)
    const agent = yield* infer(get => ({
      system: get(system),
      tools: get(tools),
      context: get(context),
    }))
    return { atom: agent, methods }
  }))
}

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
  const has = (flag: string): boolean => argv.includes(flag)
  const provider = (get("--provider") ?? "openai") as ProviderKind
  return {
    dataDir: resolve(get("--data-dir") ?? `${process.env.HOME}/datasets/beam-10m/exported`),
    provider,
    model: get("--model") ?? "gpt-6-luna",
    reasoningEffort: get("--reasoning-effort") ?? "high",
    promptV2: has("--prompt-v2"),
    concurrency: get("--concurrency") ? Number(get("--concurrency")) : 8,
    convLimit: get("--conv-limit") ? Number(get("--conv-limit")) : undefined,
    qLimit: get("--q-limit") ? Number(get("--q-limit")) : undefined,
    out: resolve(get("--out") ?? `runs/beam_log_${new Date().toISOString().slice(0, 10).replace(/-/g, "")}`),
  }
}

function resolveApiKey(provider: ProviderKind): { readonly envName: string; readonly apiKey: string } {
  if (provider === "openrouter") {
    const key = process.env.OPENROUTER_API_KEY
    if (!key) throw new Error("Set OPENROUTER_API_KEY.")
    return { envName: "OPENROUTER_API_KEY", apiKey: key }
  }
  if (provider === "vercel") {
    const key = process.env.VERCEL_AIG_KEY
    if (!key) throw new Error("Set VERCEL_AIG_KEY.")
    return { envName: "VERCEL_AIG_KEY", apiKey: key }
  }
  const key = process.env.OPENAI_API_KEY
  if (!key) throw new Error("Set OPENAI_API_KEY.")
  return { envName: "OPENAI_API_KEY", apiKey: key }
}

function gitHead(cwd: string): string {
  try {
    return execSync("git rev-parse HEAD", { cwd, encoding: "utf-8" }).trim()
  } catch {
    return "unknown"
  }
}

function makeServices(provider: ProviderKind, modelId: string, reasoningEffort: string, envName: string, apiKey: string) {
  const isChatRouted = provider === "openrouter" || provider === "vercel"
  const lockProvider = isChatRouted ? "openrouter" : provider
  const connection = provider === "openrouter"
    ? { protocol: "openai-chat-completions" as const, baseUrl: process.env.OPENROUTER_BASE_URL ?? "https://openrouter.ai/api/v1", env: [envName] }
    : provider === "vercel"
      ? { protocol: "openai-chat-completions" as const, baseUrl: process.env.VERCEL_AIG_BASE_URL ?? "https://ai-gateway.vercel.sh/v1", env: [envName] }
      : { protocol: "openai-responses" as const, baseUrl: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1", env: [envName] }
  const definitions: ModelLockData = {
    schema: 2,
    providers: { [lockProvider]: connection },
    models: [{
      provider: lockProvider,
      model_id: modelId,
      contextWindowTokens: isChatRouted ? 1_000_000 : 1_050_000,
      maxOutputTokens: 16_384,
      toolCall: true,
      structuredOutput: true,
      inputModalities: ["text"],
      outputModalities: ["text"],
      options: provider === "openai" ? { reasoning: { effort: reasoningEffort } } : { reasoning_effort: reasoningEffort },
      source: "local-bench",
    }],
  }
  const policy = { default: { provider: lockProvider, model_id: modelId }, allow: [{ provider: lockProvider, model_ids: [modelId] }] }
  const lock = Layer.succeed(ModelLock, modelLockService(definitions, policy))
  const live = liveModelServices({ credentials: { [envName]: apiKey }, timeoutMs: 300_000 }).pipe(Layer.provideMerge(lock))
  const toolsLayer = libraryServices([log]).pipe(Layer.provide(journal(LOG_POLICY)))
  return Layer.mergeAll(modelInfo, modelActs, toolsLayer).pipe(Layer.provide(live))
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
          calls.push({ callId: evt.callId, ...(evt.turnId === undefined ? {} : { turnId: evt.turnId }), input, output, cacheRead, cacheWrite, usd })
        }
      }
    } finally {
      db.close()
    }
  }
  return calls
}

async function ingestConversation(conv: BeamConversation, baseDir: string, provider: ProviderKind, modelId: string, reasoningEffort: string, systemPrompt: string) {
  const doneFlag = join(baseDir, ".ingested.json")
  if (existsSync(doneFlag)) return JSON.parse(readFileSync(doneFlag, "utf-8"))
  rmSync(baseDir, { recursive: true, force: true })
  mkdirSync(baseDir, { recursive: true })

  const services = makeServices(provider, modelId, reasoningEffort, provider === "vercel" ? "VERCEL_AIG_KEY" : "OPENAI_API_KEY", "unused")
  const actor = makeLogActor(systemPrompt)
  const t0 = Date.now()
  const program = Effect.scoped(Effect.gen(function* () {
    const host = yield* Effect.acquireRelease(
      createBunHost({
        actor,
        actorContext,
        storage: baseDir,
        services: () => services,
        searchIndex: SEARCH_INDEX_POLICY,
        logQuery: LOG_QUERY_POLICY,
      }),
      host => host.close.pipe(Effect.orDie),
    )
    const thread = yield* host.allocateRootThread({ instance: `conv-${conv.conversation_id}`, name: "main" })
    for (const turn of conv.turns) {
      yield* thread.methods.recordTurn(
        {
          seq: turn.seq,
          plan: turn.plan,
          batch: Number(turn.batch ?? 0),
          timeAnchor: turn.timeAnchor,
          role: turn.role,
          content: turn.content,
        },
        { id: `t-${turn.seq}` },
      )
    }
  }))
  const exit = await Effect.runPromiseExit(program)
  if (Exit.isFailure(exit)) throw new Error(Cause.pretty(exit.cause))
  const info = { conversation_id: conv.conversation_id, turns: conv.turns.length, ingestMs: Date.now() - t0 }
  writeFileSync(doneFlag, JSON.stringify(info, null, 2) + "\n")
  return info
}

async function runQuestion(
  convId: string,
  q: BeamQuestion,
  baseDir: string,
  taskStorage: string,
  provider: ProviderKind,
  modelId: string,
  reasoningEffort: string,
  envName: string,
  apiKey: string,
  systemPrompt: string,
) {
  rmSync(taskStorage, { recursive: true, force: true })
  cpSync(baseDir, taskStorage, { recursive: true })

  const services = makeServices(provider, modelId, reasoningEffort, envName, apiKey)
  const actor = makeLogActor(systemPrompt)
  const t0 = Date.now()
  const program = Effect.scoped(Effect.gen(function* () {
    const host = yield* Effect.acquireRelease(
      createBunHost({
        actor,
        actorContext,
        storage: taskStorage,
        services: () => services,
        searchIndex: SEARCH_INDEX_POLICY,
        logQuery: LOG_QUERY_POLICY,
      }),
      host => host.close.pipe(Effect.orDie),
    )
    const thread = yield* host.getThread({ instance: `conv-${convId}`, thread: "main" })
    if (!thread) return yield* Effect.fail(new Error(`Missing base thread for conv-${convId}`))
    const reply = yield* thread.methods.message({ text: q.question }, { id: "q1" })
    yield* thread.wait
    return { hypothesis: reply.text }
  }))
  const exit = await Effect.runPromiseExit(program)
  if (Exit.isFailure(exit)) {
    rmSync(taskStorage, { recursive: true, force: true })
    throw new Error(Cause.pretty(exit.cause))
  }
  const queryMs = Date.now() - t0
  const calls = readUsageFromStorage(taskStorage, modelId)
  rmSync(taskStorage, { recursive: true, force: true })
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
  return { ...exit.value, queryMs, calls, totals }
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const { envName, apiKey } = resolveApiKey(args.provider)

  const convFiles = readdirSync(args.dataDir)
    .filter(f => f.startsWith("conv_") && f.endsWith(".json"))
    .sort((a, b) => Number(a.slice(5, -5)) - Number(b.slice(5, -5)))
  const selectedFiles = args.convLimit !== undefined ? convFiles.slice(0, args.convLimit) : convFiles

  const runsDir = join(args.out, "runs")
  const baseRoot = join(args.out, "base_journals")
  const storageRoot = join(args.out, "storage")
  mkdirSync(runsDir, { recursive: true })
  mkdirSync(baseRoot, { recursive: true })
  mkdirSync(storageRoot, { recursive: true })

  const systemPrompt = args.promptV2 ? SYSTEM_PROMPT_V2 : SYSTEM_PROMPT

  const tasks: Array<{ convId: string; baseDir: string; q: BeamQuestion }> = []
  for (const file of selectedFiles) {
    const conv = JSON.parse(readFileSync(join(args.dataDir, file), "utf-8")) as BeamConversation
    const baseDir = join(baseRoot, `conv_${conv.conversation_id}`)
    const info = await ingestConversation(conv, baseDir, args.provider, args.model, args.reasoningEffort, systemPrompt)
    console.log(`[ingest] conv ${conv.conversation_id}: ${info.turns} turns (${info.ingestMs}ms)`)
    const qs = args.qLimit !== undefined ? conv.questions.slice(0, args.qLimit) : conv.questions
    for (const q of qs) {
      tasks.push({ convId: conv.conversation_id, baseDir, q })
    }
  }

  const manifest = {
    benchmark: "beam_10m",
    mode: args.promptV2 ? "tardigrade_stock_log_v2" : "tardigrade_stock_log",
    provider: args.provider,
    model: args.model,
    reasoningEffort: args.reasoningEffort,
    concurrency: args.concurrency,
    questionCount: tasks.length,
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
      if (idx >= tasks.length) return
      const { convId, baseDir, q } = tasks[idx]!
      const outPath = join(runsDir, `${q.qid}.json`)
      if (existsSync(outPath)) {
        completed++
        continue
      }
      let lastErr: unknown
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          const res = await runQuestion(convId, q, baseDir, join(storageRoot, q.qid), args.provider, args.model, args.reasoningEffort, envName, apiKey, systemPrompt)
          writeFileSync(outPath, JSON.stringify({
            qid: q.qid,
            conversation_id: convId,
            category: q.category,
            difficulty: q.difficulty ?? null,
            question: q.question,
            reference_answer: resolveReference(q),
            rubric: q.rubric ?? null,
            hypothesis: res.hypothesis,
            query_ms: res.queryMs,
            totals: res.totals,
            all_calls: res.calls,
          }, null, 2) + "\n")
          lastErr = undefined
          break
        } catch (err) {
          lastErr = err
          await new Promise(r => setTimeout(r, 1000 * (2 ** attempt)))
        }
      }
      if (lastErr !== undefined) {
        errors++
        console.error(`[ERROR] ${q.qid}: ${lastErr instanceof Error ? lastErr.message : String(lastErr)}`)
      }
      completed++
      if (completed % 10 === 0 || completed === tasks.length) {
        console.log(`[beam-10m log | ${args.model}] ${completed}/${tasks.length} done (errors=${errors})`)
      }
    }
  }

  await Promise.all(Array.from({ length: Math.min(args.concurrency, tasks.length) }, () => worker()))

  let totalInput = 0, totalOutput = 0, totalCacheRead = 0, totalCacheWrite = 0, totalUsd = 0, totalCalls = 0
  for (const { q } of tasks) {
    const outPath = join(runsDir, `${q.qid}.json`)
    if (!existsSync(outPath)) continue
    const rec = JSON.parse(readFileSync(outPath, "utf-8"))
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
    totals: { input: totalInput, output: totalOutput, cacheRead: totalCacheRead, cacheWrite: totalCacheWrite, usd: totalUsd, modelCalls: totalCalls },
  }
  writeFileSync(join(args.out, "summary.json"), JSON.stringify(summary, null, 2) + "\n")
  console.log(`\nSaved audit trail to ${args.out} (usd=$${totalUsd.toFixed(2)}, calls=${totalCalls}, errors=${errors})`)
}

if (import.meta.main) {
  await main()
}
