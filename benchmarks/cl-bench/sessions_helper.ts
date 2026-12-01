/**
 * CLI helper for Continual Learning Bench using Tardigrade `sessions`.
 *
 * Subcommands:
 * - `add --root <dir> --episode <n> --transcript-file <path>`: writes a
 *   completed episode verbatim into its own SQLite session DB and syncs
 *   `index.sqlite` ($0 ingest).
 * - `query --root <dir> --prompt-file <path> --model <id> --effort <level>`:
 *   runs a fresh Tardigrade actor with `multiSessionLog` over prior episodes
 *   to surface relevant rules, patterns, and feedback for the new episode.
 */

import { actorContext } from "@clavia/tardigrade-agent/actor/context"
import { agentMethods } from "@clavia/tardigrade-agent/actor/methods"
import { compact, infer, messages, tools as libraryTools } from "@clavia/tardigrade-agent/atoms"
import { liveModelServices, modelActs, modelInfo } from "@clavia/tardigrade-agent/services/model"
import { libraryServices } from "@clavia/tardigrade-agent/services/tools"
import { Actor, atom } from "@clavia/tardigrade-core"
import { ModelLock, modelLockService, type ModelLockData } from "@clavia/tardigrade-model/lock"
import { createBunHost } from "@clavia/tardigrade-platform/bun"
import { Cause, Effect, Exit, Layer } from "effect"
import { mkdirSync, readFileSync, rmSync } from "node:fs"
import { join, resolve } from "node:path"
import {
  multiSessionLog,
  multiSessionLogLayer,
  syncSessionsToGlobalIndex,
  writeSessionDb,
} from "../../lib/sessions"

const SYSTEM_PROMPT = [
  "You are the memory retrieval assistant for an online continual learning agent.",
  "Each completed past episode (task prompt, actions, observations, and final feedback/reward) is stored verbatim in its own SQLite session DB and synced into a cross-session index.",
  "Use sessions_list, sessions_search, sessions_read, and sessions_query to inspect prior episodes for learned rules, schema conventions, opponent tendencies, errors to avoid, and successful strategies relevant to the current task.",
  "Return a concise, factual brief of the relevant prior findings and actionable rules.",
].join("\n")

function getArg(argv: readonly string[], flag: string): string | undefined {
  const idx = argv.indexOf(flag)
  return idx >= 0 ? argv[idx + 1] : undefined
}

function makeServices(
  modelId: string,
  reasoningEffort: string,
  apiKey: string,
  sessionsDir: string,
  indexPath: string,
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
        maxOutputTokens: 8_192,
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
    timeoutMs: 120_000,
  }).pipe(Layer.provideMerge(lock))

  const toolsLayer = libraryServices([multiSessionLog]).pipe(
    Layer.provide(multiSessionLogLayer(sessionsDir, indexPath)),
  )
  return Layer.mergeAll(modelInfo, modelActs, toolsLayer).pipe(Layer.provide(live))
}

function makeActor() {
  return Actor.make("clbench-sessions-memory", Effect.gen(function* () {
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

async function main() {
  const argv = process.argv.slice(2)
  const cmd = argv[0]
  const root = resolve(getArg(argv, "--root") ?? "")
  const sessionsDir = join(root, "sessions")
  const indexPath = join(root, "index.sqlite")
  mkdirSync(sessionsDir, { recursive: true })

  if (cmd === "add") {
    const ep = Number(getArg(argv, "--episode") ?? "1")
    const turns = JSON.parse(readFileSync(resolve(getArg(argv, "--transcript-file")!), "utf-8")) as { role: string; content: string }[]
    writeSessionDb(sessionsDir, {
      sessionIndex: ep,
      sessionId: `episode_${ep}`,
      date: `episode_${ep}`,
      turns,
    })
    syncSessionsToGlobalIndex(sessionsDir, indexPath)
    console.log("OK")
    return
  }

  if (cmd === "query") {
    const apiKey = process.env.OPENAI_API_KEY
    if (!apiKey) throw new Error("Set OPENAI_API_KEY.")
    const modelId = getArg(argv, "--model") ?? "gpt-6-luna"
    const effort = getArg(argv, "--effort") ?? "medium"
    const promptText = readFileSync(resolve(getArg(argv, "--prompt-file")!), "utf-8")
    const threadStorage = join(root, `q_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`)
    mkdirSync(threadStorage, { recursive: true })
    const services = makeServices(modelId, effort, apiKey, sessionsDir, indexPath)
    const actor = makeActor()
    const userPrompt = `New task episode:\n${promptText.slice(0, 8000)}\n\nSearch prior episode sessions and summarize the relevant learned rules, feedback, patterns, and mistakes to avoid.`

    const program = Effect.scoped(Effect.gen(function* () {
      const host = yield* Effect.acquireRelease(
        createBunHost({ actor, actorContext, storage: threadStorage, services: () => services }),
        host => host.close.pipe(Effect.orDie),
      )
      const thread = yield* host.allocateRootThread({ instance: "clb-mem", name: "main" })
      const reply = yield* thread.methods.message({ text: userPrompt }, { id: "q1" })
      yield* thread.wait
      return reply.text
    }))

    const exit = await Effect.runPromiseExit(program)
    rmSync(threadStorage, { recursive: true, force: true })
    if (Exit.isFailure(exit)) {
      throw new Error(Cause.pretty(exit.cause))
    }
    process.stdout.write(exit.value)
    return
  }

  throw new Error(`Unknown command: ${cmd}`)
}

main().catch(err => {
  console.error(err)
  process.exit(1)
})
