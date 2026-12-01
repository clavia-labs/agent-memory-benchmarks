/**
 * LongMemEval V1 (S) bare Tardigrade ICL runner.
 *
 * Runs a bare Tardigrade agent with zero memory library and zero compaction:
 * - Places the question's verbatim dated haystack sessions in the system prompt.
 * - Sends the question as a user turn via createBunHost + liveModelServices.
 * - Supports concurrency, resume, reasoning effort, and exact per-token USD accounting.
 */

import { actorContext } from "@clavia/tardigrade-agent/actor/context"
import { agentMethods } from "@clavia/tardigrade-agent/actor/methods"
import { compact, infer, messages, tools as libraryTools } from "@clavia/tardigrade-agent/atoms"
import { liveModelServices, modelActs, modelInfo } from "@clavia/tardigrade-agent/services/model"
import { libraryServices } from "@clavia/tardigrade-agent/services/tools"
import { Actor, atom } from "@clavia/tardigrade-core"
import { ModelLock, modelLockService, type ModelLockData } from "@clavia/tardigrade-model/lock"
import { providerLayer as bedrockProviderLayer } from "@clavia/tardigrade-model/providers/bedrock"
import { createBunHost } from "@clavia/tardigrade-platform/bun"
import { Database } from "bun:sqlite"
import { Cause, Effect, Exit, Layer } from "effect"
import { execSync } from "node:child_process"
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs"
import { join, resolve } from "node:path"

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

type ProviderKind = "bedrock" | "openai" | "openrouter"

const MODEL_PRICING: Record<string, { readonly inputPerM: number; readonly cachedPerM: number; readonly outputPerM: number }> = {
  "gpt-6-luna": { inputPerM: 0.1, cachedPerM: 0.01, outputPerM: 0.5 },
  "gpt-5.6-luna": { inputPerM: 0.2, cachedPerM: 0.02, outputPerM: 1.2 },
  "gpt-6.1-terra": { inputPerM: 1.0, cachedPerM: 0.05, outputPerM: 5.0 },
  "gpt-6.1-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
  "gpt-6.2-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
  "gpt-5.4": { inputPerM: 2.5, cachedPerM: 0.25, outputPerM: 15.0 },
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
  const defaultModel = provider === "bedrock"
    ? "global.anthropic.claude-sonnet-4-6"
    : provider === "openai"
      ? "gpt-6-luna"
      : "anthropic/claude-sonnet-4.6"
  return {
    dataset: resolve(get("--dataset") ?? `${process.env.HOME}/datasets/longmemeval-v1/longmemeval_s_cleaned.json`),
    provider,
    region: get("--region") ?? process.env.AWS_REGION ?? "us-east-1",
    model: get("--model") ?? defaultModel,
    reasoningEffort: get("--reasoning-effort") ?? "high",
    concurrency: get("--concurrency") ? Number(get("--concurrency")) : 6,
    limit: get("--limit") ? Number(get("--limit")) : undefined,
    offset: get("--offset") ? Number(get("--offset")) : 0,
    verifyCache: has("--verify-cache"),
    out: resolve(get("--out") ?? `runs/longmemeval_v1_icl_${new Date().toISOString().slice(0, 10).replace(/-/g, "")}`),
  }
}

function gitHead(cwd: string): string {
  try {
    return execSync("git rev-parse HEAD", { cwd, encoding: "utf-8" }).trim()
  } catch {
    return "unknown"
  }
}

function formatHaystack(item: LmeItem): string {
  const parts: string[] = [
    "You are answering a question about a user's past conversation history.",
    "Use only the conversation history below. Answer concisely and directly.",
    "If the history does not contain enough information to answer, say so clearly.",
    "",
    "=== CONVERSATION HISTORY ===",
  ]
  for (let i = 0; i < item.haystack_sessions.length; i++) {
    const date = item.haystack_dates[i] ?? "unknown date"
    const session = item.haystack_sessions[i] ?? []
    parts.push(`\n--- Session ${i + 1} (${date}) ---`)
    for (const turn of session) {
      parts.push(`${turn.role === "user" ? "User" : "Assistant"}: ${turn.content}`)
    }
  }
  return parts.join("\n")
}

function resolveApiKey(provider: ProviderKind): { readonly envName: string; readonly apiKey: string } {
  if (provider === "bedrock") {
    const key = process.env.AWS_BEDROCK_KEY ?? process.env.AWS_BEARER_TOKEN_BEDROCK
    if (!key) throw new Error("Set AWS_BEDROCK_KEY or AWS_BEARER_TOKEN_BEDROCK.")
    return { envName: "AWS_BEDROCK_KEY", apiKey: key }
  }
  if (provider === "openai") {
    const key = process.env.OPENAI_API_KEY
    if (!key) throw new Error("Set OPENAI_API_KEY.")
    return { envName: "OPENAI_API_KEY", apiKey: key }
  }
  const key = process.env.OPENROUTER_API_KEY
  if (!key) throw new Error("Set OPENROUTER_API_KEY.")
  return { envName: "OPENROUTER_API_KEY", apiKey: key }
}

function makeModelServices(provider: ProviderKind, modelId: string, reasoningEffort: string, region: string, envName: string, apiKey: string) {
  const providerId = provider === "bedrock" ? "amazon-bedrock" : provider
  const connection = provider === "bedrock"
    ? { protocol: "bedrock-converse" as const, baseUrl: `https://bedrock-runtime.${region}.amazonaws.com`, env: [envName], region }
    : provider === "openai"
      ? { protocol: "openai-responses" as const, baseUrl: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1", env: [envName] }
      : { protocol: "openai-chat-completions" as const, baseUrl: "https://openrouter.ai/api/v1", env: [envName] }

  const definitions: ModelLockData = {
    schema: 2,
    providers: { [providerId]: connection },
    models: [
      {
        provider: providerId,
        model_id: modelId,
        contextWindowTokens: 1_050_000,
        maxOutputTokens: 16_384,
        toolCall: true,
        structuredOutput: true,
        inputModalities: ["text"],
        outputModalities: ["text"],
        ...(provider === "openai" ? { options: { reasoning: { effort: reasoningEffort } } } : {}),
        source: "local-bench",
      },
    ],
  }
  const policy = {
    default: { provider: providerId, model_id: modelId },
    allow: [{ provider: providerId, model_ids: [modelId] }],
  }
  const lock = Layer.succeed(ModelLock, modelLockService(definitions, policy))
  const live = liveModelServices({
    credentials: { [envName]: apiKey },
    timeoutMs: 180_000,
    ...(provider === "bedrock" ? {
      providerLayer: (options) => bedrockProviderLayer({
        ...options,
        provider: "bedrock",
        gateway: undefined,
        client: {
          region,
          endpoint: `https://bedrock-runtime.${region}.amazonaws.com`,
          token: { token: apiKey },
          authSchemePreference: ["httpBearerAuth"],
        },
      }),
    } : {}),
  }).pipe(Layer.provideMerge(lock))
  return Layer.mergeAll(modelInfo, modelActs, libraryServices([])).pipe(Layer.provide(live))
}

function makeIclActor(systemPrompt: string) {
  return Actor.make("lme-v1-icl", Effect.gen(function* () {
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
  provider: ProviderKind,
  modelId: string,
  reasoningEffort: string,
  region: string,
  envName: string,
  apiKey: string,
  storageRoot: string,
  verifyCache: boolean,
) {
  const systemPrompt = formatHaystack(item)
  const services = makeModelServices(provider, modelId, reasoningEffort, region, envName, apiKey)
  const actor = makeIclActor(systemPrompt)
  const storage = join(storageRoot, item.question_id)
  const userPrompt = `Current date: ${item.question_date}\n\nQuestion: ${item.question}`

  const startedAt = Date.now()
  const program = Effect.scoped(Effect.gen(function* () {
    const host = yield* Effect.acquireRelease(
      createBunHost({ actor, actorContext, storage, services: () => services }),
      host => host.close.pipe(Effect.orDie),
    )
    const thread = yield* host.allocateRootThread({ instance: item.question_id, name: "main" })
    const first = yield* thread.methods.message({ text: userPrompt }, { id: "q1" })
    yield* thread.wait
    const firstElapsedMs = Date.now() - startedAt

    let cacheProbe: { readonly text: string; readonly elapsedMs: number } | undefined
    if (verifyCache) {
      const probeStart = Date.now()
      const second = yield* thread.methods.message(
        { text: "Verify: repeat your final answer in one short sentence." },
        { id: "q2-cache-probe" },
      )
      yield* thread.wait
      cacheProbe = { text: second.text, elapsedMs: Date.now() - probeStart }
    }

    return { hypothesis: first.text, elapsedMs: firstElapsedMs, cacheProbe }
  }))

  const exit = await Effect.runPromiseExit(program)
  if (Exit.isFailure(exit)) {
    throw new Error(Cause.pretty(exit.cause))
  }
  const calls = readUsageFromStorage(storage, modelId)
  return { ...exit.value, calls, systemChars: systemPrompt.length }
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const { envName, apiKey } = resolveApiKey(args.provider)

  const allItems: LmeItem[] = JSON.parse(readFileSync(args.dataset, "utf-8"))
  const items = args.limit !== undefined
    ? allItems.slice(args.offset, args.offset + args.limit)
    : allItems.slice(args.offset)

  const runsDir = join(args.out, "runs")
  const storageDir = join(args.out, "storage")
  mkdirSync(runsDir, { recursive: true })
  mkdirSync(storageDir, { recursive: true })

  const manifest = {
    benchmark: "longmemeval_v1_s",
    mode: "tardigrade_icl_bare",
    provider: args.provider,
    region: args.provider === "bedrock" ? args.region : null,
    model: args.model,
    reasoningEffort: args.reasoningEffort,
    concurrency: args.concurrency,
    dataset: args.dataset,
    offset: args.offset,
    count: items.length,
    verifyCache: args.verifyCache,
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
      if (idx >= items.length) return
      const item = items[idx]!
      const outPath = join(runsDir, `${item.question_id}.json`)
      if (existsSync(outPath)) {
        completed++
        continue
      }
      const probeThis = args.verifyCache && idx === 0
      let lastErr: unknown
      for (let attempt = 0; attempt < 3; attempt++) {
        try {
          const result = await runItem(
            item, args.provider, args.model, args.reasoningEffort, args.region, envName, apiKey, storageDir, probeThis,
          )
          const primaryCall: UsageCall | undefined = result.calls[0]
          const probeCall: UsageCall | undefined = result.calls[1]
          const record = {
            question_id: item.question_id,
            question_type: item.question_type,
            question_date: item.question_date,
            question: item.question,
            answer: item.answer,
            hypothesis: result.hypothesis,
            system_chars: result.systemChars,
            elapsed_ms: result.elapsedMs,
            usage: primaryCall ?? null,
            cache_probe: probeThis ? { reply: result.cacheProbe, usage: probeCall ?? null } : null,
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
      if (completed % 25 === 0 || completed === items.length) {
        console.log(`[${args.model}] ${completed}/${items.length} done (errors=${errors})`)
      }
    }
  }

  await Promise.all(Array.from({ length: Math.min(args.concurrency, items.length) }, () => worker()))

  let totalInput = 0
  let totalOutput = 0
  let totalCacheRead = 0
  let totalCacheWrite = 0
  let totalUsd = 0
  for (const item of items) {
    const outPath = join(runsDir, `${item.question_id}.json`)
    if (!existsSync(outPath)) continue
    const rec = JSON.parse(readFileSync(outPath, "utf-8"))
    const u = rec.usage
    if (u) {
      totalInput += u.input ?? 0
      totalOutput += u.output ?? 0
      totalCacheRead += u.cacheRead ?? 0
      totalCacheWrite += u.cacheWrite ?? 0
      totalUsd += u.usd ?? 0
    }
  }

  const summary = {
    ...manifest,
    finishedAt: new Date().toISOString(),
    completed,
    errors,
    totals_primary_calls: {
      input: totalInput,
      output: totalOutput,
      cacheRead: totalCacheRead,
      cacheWrite: totalCacheWrite,
      usd: totalUsd,
    },
  }
  writeFileSync(join(args.out, "summary.json"), JSON.stringify(summary, null, 2) + "\n")
  console.log(`\nSaved audit trail to ${args.out} (usd=$${totalUsd.toFixed(2)}, errors=${errors})`)
}

if (import.meta.main) {
  await main()
}
