/**
 * Persistent Bun HTTP sidecar for Continual Learning Bench using Tardigrade `sessions` (+ optional `wiki`).
 *
 * Modes:
 * - `log`: acting agent runs inside a Tardigrade Actor with `multiSessionLog` (`sessions_list`,
 *   `sessions_search`, `sessions_read`, `sessions_query`) over verbatim episode SQLite DBs ($0 ingest).
 * - `log+wiki`: acting agent gets `multiSessionLog` + `wiki` (with `wiki.indexText()` injected at episode
 *   start and `wiki.note` to tag events during wake), and `/add` runs a sleep-time `wikiDreamer` pass
 *   between episodes to verify tags against raw logs, update wiki pages, and refresh the topic index.
 */

import { actorContext } from "@clavia/tardigrade-agent/actor/context"
import { agentMethods } from "@clavia/tardigrade-agent/actor/methods"
import { compact, infer, messages, tools as libraryTools } from "@clavia/tardigrade-agent/atoms"
import { liveModelServices, modelActs, modelInfo } from "@clavia/tardigrade-agent/services/model"
import { libraryServices } from "@clavia/tardigrade-agent/services/tools"
import { Actor, atom } from "@clavia/tardigrade-core"
import { wiki, wikiDreamer } from "../../lib/wiki"
import { ModelLock, modelLockService, type ModelLockData } from "@clavia/tardigrade-model/lock"
import { createBunHost } from "@clavia/tardigrade-platform/bun"
import { bunWiki } from "../../lib/bun-wiki"
import { Database } from "bun:sqlite"
import { Effect, Layer } from "effect"
import { existsSync, mkdirSync, readdirSync, rmSync } from "node:fs"
import { join, resolve } from "node:path"
import {
  multiSessionLog,
  multiSessionLogLayer,
  syncSessionsToGlobalIndex,
  writeSessionDb,
} from "../../lib/sessions"

const LOG_INSTRUCTIONS = [
  "You are an online continual-learning agent.",
  "All prior completed episodes (prompts, actions, observations, and final feedback) are stored verbatim in per-episode SQLite DBs and synced to index.sqlite.",
  "When prior episodes exist, use sessions_list, sessions_search, sessions_read, and sessions_query (SQLite SQL) directly to inspect schemas, learned rules, past errors, and successful patterns before acting.",
  "Always end your response with a single valid JSON object matching the required JSON schema.",
  "The benchmark executes the JSON action you return (for example QUERY or ANSWER); use QUERY to explore the task environment rather than guessing early or claiming you lack a tool.",
].join("\n")

const LOG_WIKI_INSTRUCTIONS = [
  "You are an online continual-learning agent.",
  "You have two complementary memory layers:",
  "1. Wiki (`wiki.list`, `wiki.read`, `wiki.search`, `wiki.links`, `wiki.note`): curated Markdown notes maintained across episodes. The topic map at episode start includes each indexed page's summary; open relevant pages (especially `overview` or domain schema/gotcha pages) with `wiki.read` before writing SQL when prior episodes exist.",
  "2. Raw episode logs (`sessions_list`, `sessions_search`, `sessions_read`, `sessions_query`): verbatim transcripts and feedback from every prior episode (seq 1..N).",
  "Use `wiki.note(seq, text)` during an episode only when you discover a surprising trap, schema migration, or rule worth consolidating during sleep-time dreaming.",
  "Always end your response with a single valid JSON object matching the required JSON schema.",
  "The benchmark executes the JSON action you return (for example QUERY or ANSWER); use QUERY to explore the task environment rather than guessing early or claiming you lack a tool.",
].join("\n")

const DREAMER_INSTRUCTIONS = [
  "You are the sleep-time dreaming agent consolidating cross-episode memory between episodes.",
  "You have `wiki` (`list`, `read`, `search`, `links`, `notes`, `write`, `set_index`) and raw episode logs (`sessions_list`, `sessions_search`, `sessions_read`, `sessions_query`).",
  "Your job after each completed episode:",
  "1. Check wake-time tags via `wiki.notes` and read `episode_${N}` via `sessions_read` whenever `N <= 3`, `FEEDBACK:` is `INCORRECT`, a migration/drift `NOTICE:` appeared, or `wiki.notes` has entries.",
  "2. On any `INCORRECT` episode, perform a failure post-mortem: inspect the exact SQL queries and observations in `sessions_read`, diagnose which table, join, filter, null-handling, or unit assumption caused the mismatch against ground truth, and record a `Gotchas / Traps` warning on the canonical page.",
  "3. Maintain canonical per-topic slugs (e.g. `overview`, domain schema pages, `gotchas`) and overwrite stale pages in place on schema drift or migration so future episodes never read outdated table or column names.",
  "4. Write high-signal `summary` fields (<= 180 chars) because the wake-time topic map renders `- slug | title: summary` at turn 0. Keep bodies concise, cited with `sources` (episode sequence numbers `1..N`), and call `wiki.set_index` with the ordered active slugs.",
  "5. Finish within at most 10 tool calls total; do not run exploratory queries or redundant reads.",
].join("\n")

function getArg(argv: readonly string[], flag: string): string | undefined {
  const idx = argv.indexOf(flag)
  return idx >= 0 ? argv[idx + 1] : undefined
}

function makeModelLayer(modelId: string, reasoningEffort: string) {
  const isRouted = modelId.includes("/")
  const useOpenRouter = isRouted && (Boolean(process.env.OPENROUTER_API_KEY) || !process.env.VERCEL_AIG_KEY)
  const lockProvider = isRouted ? (useOpenRouter ? "openrouter" : "vercel") : "openai"
  const envName = isRouted ? (useOpenRouter ? "OPENROUTER_API_KEY" : "VERCEL_AIG_KEY") : "OPENAI_API_KEY"
  const apiKey = process.env[envName]
  if (!apiKey) throw new Error(`Set ${envName}.`)

  const connection = isRouted
    ? {
        protocol: "openai-chat-completions" as const,
        baseUrl: useOpenRouter
          ? (process.env.OPENROUTER_BASE_URL ?? "https://openrouter.ai/api/v1")
          : (process.env.VERCEL_AIG_BASE_URL ?? "https://ai-gateway.vercel.sh/v1"),
        env: [envName],
      }
    : { protocol: "openai-responses" as const, baseUrl: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1", env: [envName] }

  const definitions: ModelLockData = {
    schema: 2,
    providers: { [lockProvider]: connection },
    models: [
      {
        provider: lockProvider,
        model_id: modelId,
        contextWindowTokens: isRouted ? 1_000_000 : 1_050_000,
        maxOutputTokens: 16_384,
        toolCall: true,
        structuredOutput: true,
        inputModalities: ["text"],
        outputModalities: ["text"],
        options: isRouted ? { reasoning_effort: reasoningEffort } : { reasoning: { effort: reasoningEffort } },
        source: "local-bench",
      },
    ],
  }
  const policy = {
    default: { provider: lockProvider, model_id: modelId },
    allow: [{ provider: lockProvider, model_ids: [modelId] }],
  }
  const lock = Layer.succeed(ModelLock, modelLockService(definitions, policy))
  return liveModelServices({
    credentials: { [envName]: apiKey },
    timeoutMs: 180_000,
  }).pipe(Layer.provideMerge(lock))
}

function makeActor(name: string, systemPrompt: string, outputSchema?: Record<string, unknown>) {
  return Actor.make(name, Effect.gen(function* () {
    const system = atom(systemPrompt)
    const tools = yield* libraryTools()
    const context = yield* compact(messages)
    const output = outputSchema
      ? { name: "clbench_action", schema: outputSchema as any, correction: { attempts: 2 } }
      : undefined
    const agent = yield* infer(get => ({
      system: get(system),
      tools: get(tools),
      context: get(context),
      ...(output ? { output } : {}),
    }))
    return { atom: agent, methods: agentMethods }
  }))
}

interface ActiveEpisode {
  readonly id: string
  readonly storageDir: string
  readonly host: any
  readonly thread: any
  turnCount: number
  readonly lastSeqByFile: Map<string, number>
}

interface UsageCall {
  readonly input: number | null
  readonly output: number | null
  readonly cacheRead: number | null
  readonly cacheWrite: number | null
  readonly usd: number | null
}

function listEventDbPaths(storageDir: string): string[] {
  if (!existsSync(storageDir)) return []
  const paths: string[] = []
  for (const entry of readdirSync(storageDir)) {
    const full = join(storageDir, entry)
    if (entry.endsWith(".sqlite")) {
      paths.push(full)
    } else if (entry.endsWith(".sqlite.threads")) {
      for (const child of readdirSync(full)) {
        if (child.endsWith(".sqlite")) paths.push(join(full, child))
      }
    }
  }
  return paths
}

function readUsageDelta(storageDir: string, lastSeqByFile: Map<string, number>): UsageCall[] {
  const calls: UsageCall[] = []
  for (const dbPath of listEventDbPaths(storageDir)) {
    const afterSeq = lastSeqByFile.get(dbPath) ?? -1
    const db = new Database(dbPath, { readonly: true })
    try {
      const rows = db.query("SELECT seq, event FROM experimental_events WHERE seq > ? ORDER BY seq").all(afterSeq) as { seq: number; event: string }[]
      let maxSeq = afterSeq
      for (const row of rows) {
        if (row.seq > maxSeq) maxSeq = row.seq
        const parsed = JSON.parse(row.event)
        const evt = parsed?.event ?? parsed
        if (evt?.type === "ModelReturned") {
          calls.push({
            input: evt.usage?.input ?? null,
            output: evt.usage?.output ?? null,
            cacheRead: evt.usage?.cacheRead ?? null,
            cacheWrite: evt.usage?.cacheWrite ?? null,
            usd: evt.usage?.usd ?? null,
          })
        }
      }
      lastSeqByFile.set(dbPath, maxSeq)
    } catch {
      // Ignore SQLite tables/files that do not carry experimental_events.
    } finally {
      db.close()
    }
  }
  return calls
}

async function main() {
  const argv = process.argv.slice(2)
  const root = resolve(getArg(argv, "--root") ?? "")
  const mode = getArg(argv, "--mode") ?? "log"
  const modelId = getArg(argv, "--model") ?? "gpt-6-luna"
  const dreamModelId = getArg(argv, "--dream-model") || modelId
  const effort = getArg(argv, "--effort") ?? "medium"
  const extraSystem = getArg(argv, "--system-prompt") ?? ""
  const useWiki = mode === "log+wiki"

  const sessionsDir = join(root, "sessions")
  const indexPath = join(root, "index.sqlite")
  const threadsRoot = join(root, "threads")
  mkdirSync(sessionsDir, { recursive: true })
  mkdirSync(threadsRoot, { recursive: true })

  let totalEpisodes = 0
  const wikiStore = useWiki
    ? bunWiki({
        filename: join(root, "wiki.sqlite"),
        hasEvent: seq => seq >= 1 && seq <= totalEpisodes,
      })
    : null

  const baseInstructions = useWiki ? LOG_WIKI_INSTRUCTIONS : LOG_INSTRUCTIONS
  const systemPrompt = extraSystem ? `${extraSystem}\n\n${baseInstructions}` : baseInstructions

  const wakeModelLayer = makeModelLayer(modelId, effort)
  const sessionsLayer = multiSessionLogLayer(sessionsDir, indexPath)
  const wakeToolsLayer = wikiStore
    ? libraryServices([multiSessionLog, wiki]).pipe(Layer.provide(Layer.mergeAll(sessionsLayer, wikiStore.reader)))
    : libraryServices([multiSessionLog]).pipe(Layer.provide(sessionsLayer))
  const wakeServices = Layer.mergeAll(modelInfo, modelActs, wakeToolsLayer).pipe(Layer.provide(wakeModelLayer))
  let wakeActor: ReturnType<typeof makeActor> | null = null
  let wakeSchemaKey = ""

  const dreamServices = wikiStore
    ? Layer.mergeAll(
        modelInfo,
        modelActs,
        libraryServices([multiSessionLog, wikiDreamer]).pipe(Layer.provide(Layer.mergeAll(sessionsLayer, wikiStore.dreamer))),
      ).pipe(Layer.provide(makeModelLayer(dreamModelId, effort)))
    : null
  const dreamActor = wikiStore ? makeActor("clbench-wiki-dreamer", DREAMER_INSTRUCTIONS) : null

  let active: ActiveEpisode | null = null

  async function closeActive() {
    if (!active) return
    const cur = active
    active = null
    try {
      await Effect.runPromise(cur.host.close.pipe(Effect.orDie))
    } catch {
      // ignore close errors
    }
    rmSync(cur.storageDir, { recursive: true, force: true })
  }

  async function ensureEpisode(instanceId: string, schema?: Record<string, unknown>): Promise<ActiveEpisode> {
    if (active && active.id === instanceId) return active
    await closeActive()
    const schemaKey = schema ? JSON.stringify(schema) : "__none__"
    if (!wakeActor || wakeSchemaKey !== schemaKey) {
      wakeActor = makeActor("clbench-sessions-agent", systemPrompt, schema)
      wakeSchemaKey = schemaKey
    }
    const storageDir = join(threadsRoot, `ep_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`)
    mkdirSync(storageDir, { recursive: true })
    const host = await Effect.runPromise(createBunHost({ actor: wakeActor, actorContext, storage: storageDir, services: () => wakeServices }))
    const thread = await Effect.runPromise(host.allocateRootThread({ instance: "clb", name: instanceId }))
    active = { id: instanceId, storageDir, host, thread, turnCount: 0, lastSeqByFile: new Map() }
    return active
  }

  async function runDream(episode: number, turns: readonly { role: string; content: string }[]): Promise<UsageCall[]> {
    if (!wikiStore || !dreamServices || !dreamActor) return []
    const dreamDir = join(threadsRoot, `dream_${episode}_${Date.now()}`)
    mkdirSync(dreamDir, { recursive: true })
    const feedback = [...turns].reverse().find(t => t.content.startsWith("FEEDBACK:"))?.content ?? ""
    const isIncorrect = feedback.includes("INCORRECT")
    const hasMigration = turns.some(t => t.content.includes("NOTICE:"))
    const mustRead = episode <= 3 || isIncorrect || hasMigration
    const dreamPrompt = [
      `Episode ${episode} just completed (session_id="episode_${episode}").`,
      feedback ? `Final outcome: ${feedback.slice(0, 600)}` : "",
      `1. Call wiki.notes({ from: 1, through: ${episode} }) to see any wake-time tags.`,
      mustRead
        ? `2. REQUIRED: Call sessions_read on episode_${episode} (${isIncorrect ? "perform a failure post-mortem on why the submitted SQL/answer differed from ground truth" : hasMigration ? "schema drift/migration detected; replace stale schema pages" : "initial schema discovery"}) and check existing pages with wiki.list.`
        : `2. Inspect episode_${episode} with sessions_read if needed, and check existing pages with wiki.list.`,
      `3. Update or overwrite canonical wiki pages (with concise summaries <= 180 chars and sources: [episode_seq]) and call wiki.set_index if the topic map changed. If nothing new needs saving, say "No updates needed."`,
    ].filter(Boolean).join("\n")

    const host = await Effect.runPromise(createBunHost({ actor: dreamActor, actorContext, storage: dreamDir, services: () => dreamServices }))
    try {
      const thread = await Effect.runPromise(host.allocateRootThread({ instance: "clb-dream", name: `dream_${episode}` }))
      await Effect.runPromise(Effect.gen(function* () {
        yield* thread.methods.message({ text: dreamPrompt }, { id: `d${episode}` })
        yield* thread.wait
      }))
      return readUsageDelta(dreamDir, new Map())
    } finally {
      try {
        await Effect.runPromise(host.close.pipe(Effect.orDie))
      } catch {
        // ignore close errors
      }
      rmSync(dreamDir, { recursive: true, force: true })
    }
  }

  const server = Bun.serve({
    port: 0,
    idleTimeout: 255,
    async fetch(req) {
      const url = new URL(req.url)
      try {
        if (url.pathname === "/respond") {
          const body = await req.json() as {
            instanceId: string
            prompt: string
            schema: Record<string, unknown>
            episodeCount: number
            isFirstTurn: boolean
          }
          let prefix = ""
          if (body.isFirstTurn) {
            const wikiIndex = wikiStore ? wikiStore.indexText() : ""
            const status = body.episodeCount > 0
              ? `[Memory status: ${body.episodeCount} completed prior episodes (seq 1..${body.episodeCount}) are stored in sessions/ and indexed in index.sqlite. Use sessions_*${wikiStore ? " and wiki.*" : ""} tools if prior experience helps.]`
              : `[Memory status: 0 prior episodes yet (this is the first episode).]`
            prefix = wikiIndex ? `${status}\n\n${wikiIndex}\n\n` : `${status}\n\n`
          }
          const schemaFooter = `\n\nRespond with a single valid JSON object matching this JSON Schema (no prose before or after the JSON):\n${JSON.stringify(body.schema)}`
          const text = `${prefix}${body.prompt}${schemaFooter}`
          const runTurn = async (id: string, promptText: string) => {
            let ep = await ensureEpisode(id)
            ep.turnCount += 1
            const reply = await Effect.runPromise(Effect.gen(function* () {
              const out = yield* ep.thread.methods.message({ text: promptText }, { id: `t${ep.turnCount}` })
              yield* ep.thread.wait
              return out
            }).pipe(Effect.timeout("240 seconds")))
            const calls = readUsageDelta(ep.storageDir, ep.lastSeqByFile)
            return { text: reply.text, calls }
          }

          let res = await runTurn(body.instanceId, text).catch(async err => {
            await closeActive()
            throw err
          })
          const allCalls: UsageCall[] = [...res.calls]

          // If the gateway/model returned empty text, reset the thread once so the empty assistant turn doesn't poison retries.
          if (!res.text.trim()) {
            await closeActive()
            res = await runTurn(`${body.instanceId}_empty`, text)
            allCalls.push(...res.calls)
          }
          return Response.json({ text: res.text, calls: allCalls })
        }

        if (url.pathname === "/add") {
          const body = await req.json() as {
            episode: number
            turns: { role: string; content: string }[]
            skipDream?: boolean
          }
          await closeActive()
          writeSessionDb(sessionsDir, {
            sessionIndex: body.episode,
            sessionId: `episode_${body.episode}`,
            date: `episode_${body.episode}`,
            turns: body.turns,
          })
          syncSessionsToGlobalIndex(sessionsDir, indexPath)
          if (body.episode > totalEpisodes) totalEpisodes = body.episode
          const dreamCalls = body.skipDream ? [] : await runDream(body.episode, body.turns)
          return Response.json({ ok: true, calls: dreamCalls })
        }

        if (url.pathname === "/stop") {
          await closeActive()
          wikiStore?.close()
          setTimeout(() => process.exit(0), 20)
          return Response.json({ ok: true })
        }

        return Response.json({ error: "Not found" }, { status: 404 })
      } catch (err) {
        return Response.json({ error: err instanceof Error ? err.message : String(err) }, { status: 500 })
      }
    },
  })

  console.log(JSON.stringify({ port: server.port }))
}

main().catch(err => {
  console.error(err)
  process.exit(1)
})
