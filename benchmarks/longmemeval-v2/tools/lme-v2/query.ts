/**
 * LongMemEval V2 query entrypoint for Tardigrade `sessions` with screenshot viewing.
 *
 * Runs a fresh Tardigrade actor with `multiSessionLog` tools plus `screenshots_view`
 * over the ingested trajectory sessions (`<base>/sessions` + `<base>/index.sqlite`),
 * and writes `<sandbox>/memory_module_output.json` matching the CodexMemory span contract.
 */

import { actorContext } from "@clavia/tardigrade-agent/actor/context"
import { agentMethods } from "@clavia/tardigrade-agent/actor/methods"
import { compact, infer, messages, tools as libraryTools } from "@clavia/tardigrade-agent/atoms"
import { liveModelServices, modelActs, modelInfo } from "@clavia/tardigrade-agent/services/model"
import { libraryServices } from "@clavia/tardigrade-agent/services/tools"
import { Actor, atom } from "@clavia/tardigrade-core"
import { Library, MethodDescription, MethodHints } from "@clavia/tardigrade-libraries"
import { ModelLock, modelLockService, type ModelLockData } from "@clavia/tardigrade-model/lock"
import { ToolResult } from "@clavia/tardigrade-model/object/content"
import { createBunHost } from "@clavia/tardigrade-platform/bun"
import { Database } from "bun:sqlite"
import { Cause, Effect, Exit, Layer, Schema } from "effect"
import { Rpc } from "effect/rpc"
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs"
import { join, resolve } from "node:path"
import { multiSessionLog, multiSessionLogLayer } from "../../../../lib/sessions"

const SYSTEM_PROMPT = [
  "You are acting as a memory retrieval module for LongMemEval V2.",
  "Each agent trajectory is stored verbatim as its own SQLite session DB and synced into a cross-session index.",
  "Use sessions_search (FTS5), sessions_read (read turns/states from a trajectory session), sessions_list (trajectory overview), and sessions_query (read-only SQL over sessions and turns) to locate the exact supporting trajectory_id and state_index spans.",
  "If question.json contains an image field, call screenshots_view({ question_image: true }) first to inspect the question image. Use screenshots_view({ trajectory_id, state_index }) whenever visual layout, colors, charts, icons, or UI details are needed.",
  "Rules:",
  "- Gather the exact supporting spans and concise factual notes for the downstream reader. Put the most important spans first.",
  "- Total states across all trajectory_spans must be at most 20 (counting start_state_index..end_state_index inclusively).",
  "- In `## Support Analysis`, clearly state what the retrieved spans establish for the question (the exact values, states, or workflow steps observed) and cite the supporting trajectory_id and state_index.",
  "- If the evidence contradicts the question's premise (for example, a requested filter, button, field, or workflow does not exist on the recorded page/environment), explicitly state that the question's premise is wrong and describe what the recorded UI/environment actually shows so the downstream reader can explain why the premise is flawed instead of outputting UNKNOWN.",
  "- Reject nearby-but-not-exact matches and do not extrapolate across unrelated workflows. Only state that evidence is missing if the relevant page, item, or workflow was genuinely never visited in any session.",
  "- Return ONLY valid JSON with keys `memory_markdown` (containing `## Support Analysis` and `## Relevant Procedure and Hint Notes`) and `trajectory_spans` (`[{ \"trajectory_id\": \"...\", \"start_state_index\": 0, \"end_state_index\": 0 }]`).",
].join("\n")

const ViewScreenshotInput = Schema.Struct({
  trajectory_id: Schema.optionalKey(Schema.NullOr(Schema.String)),
  state_index: Schema.optionalKey(Schema.NullOr(Schema.Int.check(Schema.isGreaterThanOrEqualTo(0)))),
  question_image: Schema.optionalKey(Schema.NullOr(Schema.Boolean)),
})

const screenshots = Library.make(
  "screenshots",
  Rpc.make("view", { payload: ViewScreenshotInput, success: ToolResult, error: Schema.String })
    .annotate(MethodDescription, "View a PNG screenshot: pass { question_image: true } to view the question image from question.json, or pass { trajectory_id, state_index } to view one trajectory state's screenshot.")
    .annotate(MethodHints, { readOnlyHint: true, openWorldHint: false }),
)

function resolveScreenshotPath(sandboxDir: string, trajectoryId: string, stateIndex: number): string | null {
  const trajDir = join(sandboxDir, "trajectories", trajectoryId)
  const padded = join(trajDir, "screenshots", `${String(stateIndex).padStart(4, "0")}.png`)
  if (existsSync(padded)) return padded
  const raw = join(trajDir, "screenshots", `${stateIndex}.png`)
  if (existsSync(raw)) return raw
  const trajJson = join(trajDir, "trajectory.json")
  if (existsSync(trajJson)) {
    try {
      const parsed = JSON.parse(readFileSync(trajJson, "utf-8")) as { states?: readonly { state_index?: number; screenshot?: string }[] }
      const state = parsed.states?.[stateIndex] ?? parsed.states?.find(s => s.state_index === stateIndex)
      if (state?.screenshot) {
        const p = join(trajDir, state.screenshot)
        if (existsSync(p)) return p
        const base = p.split("/").at(-1)
        if (base) {
          const alt = join(trajDir, "screenshots", base)
          if (existsSync(alt)) return alt
        }
      }
    } catch {
      return null
    }
  }
  return null
}

function resolveQuestionImagePath(sandboxDir: string): string | null {
  const qPath = join(sandboxDir, "question.json")
  if (existsSync(qPath)) {
    try {
      const parsed = JSON.parse(readFileSync(qPath, "utf-8")) as { question?: { image?: string }; image?: string }
      const rel = parsed.question?.image ?? parsed.image
      if (typeof rel === "string" && rel.trim()) {
        const candidate = join(sandboxDir, rel)
        if (existsSync(candidate)) return candidate
      }
    } catch {
      // fall through to default filename
    }
  }
  const fallback = join(sandboxDir, "question_image.png")
  return existsSync(fallback) ? fallback : null
}

function screenshotsLayer(sandboxDir: string) {
  return Layer.succeed(screenshots, {
    view: ({ trajectory_id, state_index, question_image }) => Effect.try({
      try: () => {
        if (question_image || (!trajectory_id && state_index == null)) {
          const path = resolveQuestionImagePath(sandboxDir)
          if (!path) throw new Error("No question image found in sandbox.")
          const bytes = new Uint8Array(readFileSync(path))
          const filename = path.split("/").at(-1) ?? "question_image.png"
          const mediaType = filename.endsWith(".jpg") || filename.endsWith(".jpeg") ? "image/jpeg" : "image/png"
          return { content: [{ type: "file" as const, filename, mediaType, byteSize: bytes.byteLength, bytes }] }
        }
        if (!trajectory_id || state_index == null) {
          throw new Error("Pass either { question_image: true } or both { trajectory_id, state_index }.")
        }
        const path = resolveScreenshotPath(sandboxDir, trajectory_id, state_index)
        if (!path) throw new Error(`Missing screenshot for trajectory_id=${trajectory_id} state_index=${state_index}`)
        const bytes = new Uint8Array(readFileSync(path))
        const filename = `${trajectory_id}_${String(state_index).padStart(4, "0")}.png`
        return { content: [{ type: "file" as const, filename, mediaType: "image/png", byteSize: bytes.byteLength, bytes }] }
      },
      catch: err => err instanceof Error ? err.message : String(err),
    }),
  })
}

function parseArgs(argv: readonly string[]) {
  const get = (flag: string): string | undefined => {
    const idx = argv.indexOf(flag)
    return idx >= 0 ? argv[idx + 1] : undefined
  }
  const base = get("--base")
  const sandbox = get("--sandbox")
  const out = get("--out")
  if (!base || !sandbox || !out) {
    throw new Error("Usage: bun query.ts --base <dir> --sandbox <dir> --out <json> [--timeout <ms>] [--policy <json>]")
  }
  const policyRaw = get("--policy")
  const policy = policyRaw ? JSON.parse(policyRaw) as Record<string, unknown> : {}
  const modelId = String(policy.model ?? process.env.LME_TARDIGRADE_MODEL ?? "gpt-6-luna").replace(/^openai\//, "")
  const reasoningEffort = String(policy.reasoningEffort ?? process.env.LME_TARDIGRADE_REASONING_EFFORT ?? "high")
  return {
    base: resolve(base),
    sandbox: resolve(sandbox),
    out: resolve(out),
    modelId,
    reasoningEffort,
  }
}

function makeServices(
  modelId: string,
  reasoningEffort: string,
  apiKey: string,
  sessionsDir: string,
  indexPath: string,
  sandboxDir: string,
) {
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
        inputModalities: ["text", "image"],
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

  const toolsLayer = libraryServices([multiSessionLog, screenshots]).pipe(
    Layer.provide(multiSessionLogLayer(sessionsDir, indexPath)),
    Layer.provide(screenshotsLayer(sandboxDir)),
  )
  return Layer.mergeAll(modelInfo, modelActs, toolsLayer).pipe(Layer.provide(live))
}

function makeActor() {
  return Actor.make("lme-v2-sessions-vision", Effect.gen(function* () {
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

function extractJson(text: string): { memory_markdown: string; trajectory_spans: unknown[] } {
  const trimmed = text.trim()
  const fence = trimmed.match(/```(?:json)?\s*([\s\S]*?)```/)
  const candidate = fence ? fence[1]!.trim() : trimmed
  const parsed = JSON.parse(candidate) as { memory_markdown?: unknown; trajectory_spans?: unknown }
  return {
    memory_markdown: typeof parsed.memory_markdown === "string" ? parsed.memory_markdown : "## Support Analysis\n\n## Relevant Procedure and Hint Notes\n",
    trajectory_spans: Array.isArray(parsed.trajectory_spans) ? parsed.trajectory_spans : [],
  }
}

function findSqliteFiles(dir: string): string[] {
  const found: string[] = []
  if (!existsSync(dir)) return found
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const full = join(dir, entry.name)
    if (entry.isDirectory()) found.push(...findSqliteFiles(full))
    else if (entry.name.endsWith(".sqlite") || entry.name.endsWith(".db")) found.push(full)
  }
  return found
}

const MODEL_PRICING: Record<string, { readonly inputPerM: number; readonly cachedPerM: number; readonly outputPerM: number }> = {
  "gpt-6-luna": { inputPerM: 0.1, cachedPerM: 0.01, outputPerM: 0.5 },
  "gpt-5.6-luna": { inputPerM: 0.2, cachedPerM: 0.02, outputPerM: 1.2 },
  "gpt-6.1-terra": { inputPerM: 1.0, cachedPerM: 0.05, outputPerM: 5.0 },
  "gpt-6.1-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
  "gpt-6.2-sol": { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
}

function estimateUsd(model: string, input: number, cacheRead: number, output: number): number {
  const tier = MODEL_PRICING[model]
  if (!tier) return 0
  const uncached = Math.max(0, input - cacheRead)
  return (uncached * tier.inputPerM + cacheRead * tier.cachedPerM + output * tier.outputPerM) / 1_000_000
}

function readUsageAndTrajectory(storageDir: string, modelId: string) {
  let input = 0
  let output = 0
  let cacheRead = 0
  let usd = 0
  let modelCalls = 0
  const events: unknown[] = []
  for (const file of findSqliteFiles(storageDir)) {
    const db = new Database(file, { readonly: true })
    try {
      const hasTable = db.query("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experimental_events'").get()
      if (!hasTable) continue
      const rows = db.query("SELECT seq, event FROM experimental_events ORDER BY seq").all() as { seq: number; event: string }[]
      for (const row of rows) {
        const parsed = JSON.parse(row.event)
        const evt = parsed?.event ?? parsed
        const type = evt?.type
        if (type === "ModelReturned") {
          const inp = evt.usage?.input ?? 0
          const out = evt.usage?.output ?? 0
          const cr = evt.usage?.cacheRead ?? 0
          input += inp
          output += out
          cacheRead += cr
          usd += evt.usage?.usd ?? estimateUsd(modelId, inp, cr, out)
          modelCalls++
          events.push({
            seq: row.seq,
            type,
            text: evt.text ?? "",
            toolCalls: evt.toolCalls ?? [],
            usage: evt.usage ?? null,
          })
        } else if (type === "ToolReturned" || type === "ToolFailed") {
          events.push({ seq: row.seq, ...evt })
        }
      }
    } finally {
      db.close()
    }
  }
  return { usage: { input, output, cacheRead, usd, modelCalls }, trajectory: events }
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const apiKey = process.env.OPENAI_API_KEY
  if (!apiKey) throw new Error("Set OPENAI_API_KEY.")

  const sessionsDir = join(args.base, "sessions")
  const indexPath = join(args.base, "index.sqlite")
  const questionJson = readFileSync(join(args.sandbox, "question.json"), "utf-8")
  const threadStorage = join(args.sandbox, "tardigrade_thread")
  mkdirSync(threadStorage, { recursive: true })

  const services = makeServices(args.modelId, args.reasoningEffort, apiKey, sessionsDir, indexPath, args.sandbox)
  const actor = makeActor()
  const prompt = `Question payload:\n${questionJson}\n\nSearch the trajectory sessions and return ONLY the JSON object for memory_module_output.json.`

  const program = Effect.scoped(Effect.gen(function* () {
    const host = yield* Effect.acquireRelease(
      createBunHost({ actor, actorContext, storage: threadStorage, services: () => services }),
      host => host.close.pipe(Effect.orDie),
    )
    const thread = yield* host.allocateRootThread({ instance: "lme-v2-vision", name: "main" })
    const reply = yield* thread.methods.message({ text: prompt }, { id: "q1" })
    yield* thread.wait
    return reply.text
  }))

  const exit = await Effect.runPromiseExit(program)
  if (Exit.isFailure(exit)) {
    throw new Error(Cause.pretty(exit.cause))
  }

  const outputObj = extractJson(exit.value)
  writeFileSync(join(args.sandbox, "memory_module_output.json"), JSON.stringify(outputObj, null, 2) + "\n")

  const { usage, trajectory } = readUsageAndTrajectory(threadStorage, args.modelId)
  writeFileSync(args.out, JSON.stringify({ model: args.modelId, reasoningEffort: args.reasoningEffort, usage, trajectory }, null, 2) + "\n")
  rmSync(threadStorage, { recursive: true, force: true })
}

main().catch(err => {
  console.error(err)
  process.exit(1)
})
