/**
 * BEAM bare Tardigrade ICL runner.
 *
 * Runs a bare Tardigrade agent with zero memory library and zero compaction:
 * - Places the conversation's verbatim turns in the system prompt.
 * - Warms the first question of each conversation before fanning out the rest
 *   so provider prompt caching applies across all questions in a conversation.
 * - Supports concurrency, resume, reasoning effort, and exact per-token USD accounting.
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
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs"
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

type ProviderKind = "openai" | "vercel"

const MODEL_PRICING: Record<string, { readonly inputPerM: number; readonly cachedPerM: number; readonly outputPerM: number }> = {
  "gpt-6-luna": { inputPerM: 0.1, cachedPerM: 0.01, outputPerM: 0.5 },
  "gpt-5.6-luna": { inputPerM: 0.2, cachedPerM: 0.02, outputPerM: 1.2 },
  "gpt-6.1-terra": { inputPerM: 1.0, cachedPerM: 0.05, outputPerM: 5.0 },
  "gpt-6.1-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
  "gpt-6.2-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
  "anthropic/claude-sonnet-5.5": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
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
  const provider = (get("--provider") ?? "openai") as ProviderKind
  return {
    dataDir: resolve(get("--data-dir") ?? `${process.env.HOME}/datasets/beam/100k/exported`),
    provider,
    model: get("--model") ?? "gpt-6-luna",
    reasoningEffort: get("--reasoning-effort") ?? "high",
    concurrency: get("--concurrency") ? Number(get("--concurrency")) : 8,
    convLimit: get("--conv-limit") ? Number(get("--conv-limit")) : undefined,
    qLimit: get("--q-limit") ? Number(get("--q-limit")) : undefined,
    out: resolve(get("--out") ?? `runs/beam_icl_${new Date().toISOString().slice(0, 10).replace(/-/g, "")}`),
  }
}

function resolveApiKey(provider: ProviderKind): { readonly envName: string; readonly apiKey: string } {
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

function formatConversationPrompt(conv: BeamConversation): string {
  const parts: string[] = [
    "You are answering a question about a long-term conversation history.",
    "Use only the conversation history below. Check `timeAnchor`, `batch`, and `seq` carefully for temporal ordering, contradictions, or updated facts.",
    "If the conversation history does not contain enough information to answer, clearly state that it is not mentioned.",
    "Answer concisely and directly.",
    "",
    "=== CONVERSATION HISTORY ===",
  ]
  for (const turn of conv.turns) {
    parts.push(`[seq=${turn.seq} batch=${turn.batch ?? 0} timeAnchor=${turn.timeAnchor}] ${turn.role}: ${turn.content}`)
  }
  return parts.join("\n")
}

function makeServices(provider: ProviderKind, modelId: string, reasoningEffort: string, envName: string, apiKey: string) {
  const lockProvider = provider === "vercel" ? "openrouter" : provider
  const connection = provider === "vercel"
    ? { protocol: "openai-chat-completions" as const, baseUrl: "https://ai-gateway.vercel.sh/v1", env: [envName] }
    : { protocol: "openai-responses" as const, baseUrl: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1", env: [envName] }
  const definitions: ModelLockData = {
    schema: 2,
    providers: { [lockProvider]: connection },
    models: [{
      provider: lockProvider,
      model_id: modelId,
      contextWindowTokens: provider === "vercel" ? 1_000_000 : 1_050_000,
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
  return Layer.mergeAll(modelInfo, modelActs, libraryServices([])).pipe(Layer.provide(live))
}

function makeIclActor(systemPrompt: string) {
  return Actor.make("beam-icl", Effect.gen(function* () {
    const system = atom(systemPrompt)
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
          calls.push({ callId: evt.callId, ...(evt.turnId === undefined ? {} : { turnId: evt.turnId }), input, output, cacheRead, cacheWrite, usd })
        }
      }
    } finally {
      db.close()
    }
  }
  return calls
}

async function runQuestion(
  convId: string,
  systemPrompt: string,
  q: BeamQuestion,
  taskStorage: string,
  provider: ProviderKind,
  modelId: string,
  reasoningEffort: string,
  envName: string,
  apiKey: string,
) {
  rmSync(taskStorage, { recursive: true, force: true })
  mkdirSync(taskStorage, { recursive: true })

  const services = makeServices(provider, modelId, reasoningEffort, envName, apiKey)
  const actor = makeIclActor(systemPrompt)
  const t0 = Date.now()
  const program = Effect.scoped(Effect.gen(function* () {
    const host = yield* Effect.acquireRelease(
      createBunHost({
        actor,
        actorContext,
        storage: taskStorage,
        services: () => services,
      }),
      host => host.close.pipe(Effect.orDie),
    )
    const thread = yield* host.allocateRootThread({ instance: `conv-${convId}-${q.qid}`, name: "main" })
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
  const storageRoot = join(args.out, "storage")
  mkdirSync(runsDir, { recursive: true })
  mkdirSync(storageRoot, { recursive: true })

  const conversations: Array<{ conv: BeamConversation; systemPrompt: string; qs: readonly BeamQuestion[] }> = []
  let totalQuestions = 0
  for (const file of selectedFiles) {
    const conv = JSON.parse(readFileSync(join(args.dataDir, file), "utf-8")) as BeamConversation
    const qs = args.qLimit !== undefined ? conv.questions.slice(0, args.qLimit) : conv.questions
    conversations.push({ conv, systemPrompt: formatConversationPrompt(conv), qs })
    totalQuestions += qs.length
  }

  const manifest = {
    benchmark: "beam_icl",
    mode: "tardigrade_bare_icl",
    provider: args.provider,
    model: args.model,
    reasoningEffort: args.reasoningEffort,
    concurrency: args.concurrency,
    questionCount: totalQuestions,
    tardigradeSha: gitHead(process.env.TARDIGRADE_DIR ?? resolve(import.meta.dir, "../../vendor/tardigrade")),
    benchRepoSha: gitHead(resolve(import.meta.dir, "../..")),
    startedAt: new Date().toISOString(),
  }
  writeFileSync(join(args.out, "manifest.json"), JSON.stringify(manifest, null, 2) + "\n")

  let completed = 0
  let errors = 0

  async function processQuestion(convId: string, systemPrompt: string, q: BeamQuestion) {
    const outPath = join(runsDir, `${q.qid}.json`)
    if (existsSync(outPath)) {
      completed++
      return
    }
    let lastErr: unknown
    for (let attempt = 0; attempt < 3; attempt++) {
      try {
        const res = await runQuestion(convId, systemPrompt, q, join(storageRoot, q.qid), args.provider, args.model, args.reasoningEffort, envName, apiKey)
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
    if (completed % 10 === 0 || completed === totalQuestions) {
      console.log(`[beam icl | ${args.model}] ${completed}/${totalQuestions} done (errors=${errors})`)
    }
  }

  for (const { conv, systemPrompt, qs } of conversations) {
    const pending = qs.filter(q => !existsSync(join(runsDir, `${q.qid}.json`)))
    completed += qs.length - pending.length
    if (pending.length === 0) continue

    // Warm the conversation prefix with the first pending question before fanning out.
    const [first, ...rest] = pending
    await processQuestion(conv.conversation_id, systemPrompt, first!)

    let cursor = 0
    await Promise.all(
      Array.from({ length: Math.min(args.concurrency, rest.length) }, async () => {
        while (true) {
          const idx = cursor++
          if (idx >= rest.length) return
          await processQuestion(conv.conversation_id, systemPrompt, rest[idx]!)
        }
      }),
    )
  }

  let totalInput = 0, totalOutput = 0, totalCacheRead = 0, totalCacheWrite = 0, totalUsd = 0, totalCalls = 0
  for (const { qs } of conversations) {
    for (const q of qs) {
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
