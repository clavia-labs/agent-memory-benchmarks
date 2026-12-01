/**
 * DolphinBench bare Tardigrade ICL runner.
 *
 * Runs a single DolphinBench test interaction using the latest local Tardigrade agent with zero memory library:
 * - Places the persona's ~500K verbatim chronological history in the system prompt (cached prefix across all 200 tests).
 * - Connects to DolphinBench's local stdio MCP server (request.apps) and exposes ONLY its simulated app tools.
 * - Extracts exact per-call usage (input, output, cacheRead, cacheWrite, usd) and full tool trace from the SQLite journal.
 */

import { actorContext, ToolCatalog } from "@clavia/tardigrade-agent/actor/context"
import { agentMethods } from "@clavia/tardigrade-agent/actor/methods"
import { compact, infer, messages, tools as libraryTools } from "@clavia/tardigrade-agent/atoms"
import { ExecuteTool } from "@clavia/tardigrade-agent/contracts/acts"
import { liveModelServices, modelActs, modelInfo } from "@clavia/tardigrade-agent/services/model"
import { Actor, atom } from "@clavia/tardigrade-core"
import type { ToolSpec } from "@clavia/tardigrade-libraries/types"
import { ModelLock, modelLockService, type ModelLockData } from "@clavia/tardigrade-model/lock"
import { createBunHost } from "@clavia/tardigrade-platform/bun"
import { Database } from "bun:sqlite"
import { Cause, Effect, Exit, Layer, Schema } from "effect"
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs"
import { dirname, join, resolve } from "node:path"

interface AppsConfig {
  readonly command: string
  readonly args: readonly string[]
  readonly env?: Readonly<Record<string, string>>
}

interface PricingTier {
  readonly inputPerM: number
  readonly cachedPerM: number
  readonly outputPerM: number
}

interface ModelPricingSpec {
  readonly base: PricingTier
  readonly over272k?: PricingTier
}

const MODEL_PRICING: Record<string, ModelPricingSpec> = {
  "gpt-5.6-luna": {
    base: { inputPerM: 0.2, cachedPerM: 0.02, outputPerM: 1.2 },
    over272k: { inputPerM: 0.4, cachedPerM: 0.04, outputPerM: 1.8 },
  },
  "gpt-6-luna": {
    base: { inputPerM: 0.1, cachedPerM: 0.01, outputPerM: 0.5 },
    over272k: { inputPerM: 0.2, cachedPerM: 0.02, outputPerM: 0.75 },
  },
  "gpt-6.1-terra": {
    base: { inputPerM: 1.0, cachedPerM: 0.05, outputPerM: 5.0 },
    over272k: { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 7.5 },
  },
  "gpt-6.1-sol": {
    base: { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
    over272k: { inputPerM: 4.0, cachedPerM: 0.2, outputPerM: 15.0 },
  },
  "gpt-6.2-sol": {
    base: { inputPerM: 2.0, cachedPerM: 0.1, outputPerM: 10.0 },
    over272k: { inputPerM: 4.0, cachedPerM: 0.2, outputPerM: 15.0 },
  },
}

function estimateUsd(model: string, input: number, cacheRead: number, output: number): number | null {
  const spec = MODEL_PRICING[model]
  if (!spec) return null
  const tier = spec.over272k && input > 272_000 ? spec.over272k : spec.base
  const uncached = Math.max(0, input - cacheRead)
  return (uncached * tier.inputPerM + cacheRead * tier.cachedPerM + output * tier.outputPerM) / 1_000_000
}

// StdioMcpClient speaks newline-delimited JSON-RPC 2.0 to DolphinBench's local mock_mcp server.
class StdioMcpClient {
  private proc: ReturnType<typeof Bun.spawn>
  private nextId = 1
  private pending = new Map<number, { resolve: (v: any) => void; reject: (e: Error) => void }>()
  private buffer = ""
  private decoder = new TextDecoder()

  constructor(apps: AppsConfig) {
    this.proc = Bun.spawn([apps.command, ...apps.args], {
      env: { ...process.env, ...(apps.env ?? {}) },
      stdin: "pipe",
      stdout: "pipe",
      stderr: "pipe",
    })
    void this.readLoop()
  }

  private async readLoop() {
    const reader = (this.proc.stdout as ReadableStream<Uint8Array>).getReader()
    try {
      while (true) {
        const { done, value } = await reader.read()
        if (done) break
        this.buffer += this.decoder.decode(value, { stream: true })
        let idx: number
        while ((idx = this.buffer.indexOf("\n")) >= 0) {
          const line = this.buffer.slice(0, idx).trim()
          this.buffer = this.buffer.slice(idx + 1)
          if (!line) continue
          try {
            const msg = JSON.parse(line)
            if (typeof msg.id === "number" && this.pending.has(msg.id)) {
              const entry = this.pending.get(msg.id)!
              this.pending.delete(msg.id)
              if (msg.error) entry.reject(new Error(`MCP error ${msg.error.code}: ${msg.error.message}`))
              else entry.resolve(msg.result)
            }
          } catch {
            // ignore non-JSON log lines
          }
        }
      }
    } finally {
      for (const entry of this.pending.values()) entry.reject(new Error("MCP server closed"))
      this.pending.clear()
    }
  }

  private sendRaw(payload: object) {
    const stdin = this.proc.stdin as { write: (s: string) => void; flush?: () => void }
    stdin.write(JSON.stringify(payload) + "\n")
    stdin.flush?.()
  }

  request(method: string, params: object = {}): Promise<any> {
    const id = this.nextId++
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject })
      this.sendRaw({ jsonrpc: "2.0", id, method, params })
    })
  }

  async initialize(): Promise<void> {
    await this.request("initialize", {
      protocolVersion: "2024-11-05",
      capabilities: {},
      clientInfo: { name: "tardigrade-dolphinbench-icl", version: "0.1.0" },
    })
    this.sendRaw({ jsonrpc: "2.0", method: "notifications/initialized" })
  }

  async listTools(): Promise<ToolSpec[]> {
    const result = await this.request("tools/list", {})
    const tools = (result?.tools ?? []) as Array<{ name: string; description?: string; inputSchema?: Schema.Json }>
    return tools.map(t => ({
      name: t.name,
      description: t.description ?? "",
      inputSchema: (t.inputSchema ?? { type: "object", properties: {} }) as Schema.Json,
    }))
  }

  async callTool(name: string, args: unknown): Promise<{ text: string; isError: boolean }> {
    const result = await this.request("tools/call", {
      name,
      arguments: args && typeof args === "object" ? args : {},
    })
    const content = Array.isArray(result?.content) ? result.content : []
    const text = content
      .map((part: any) => (part?.type === "text" ? String(part.text ?? "") : JSON.stringify(part)))
      .join("\n")
    return { text: text || JSON.stringify(result), isError: Boolean(result?.isError) }
  }

  async close(): Promise<void> {
    try {
      ;(this.proc.stdin as { end?: () => void }).end?.()
    } catch {
      // ignore
    }
    this.proc.kill()
    await this.proc.exited.catch(() => undefined)
  }
}

function parseArgs(argv: readonly string[]) {
  const get = (flag: string): string | undefined => {
    const idx = argv.indexOf(flag)
    return idx >= 0 ? argv[idx + 1] : undefined
  }
  const history = get("--history")
  const appsJson = get("--apps-json")
  const messageFile = get("--message-file")
  const out = get("--out")
  const storage = get("--storage")
  if (!history || !appsJson || !messageFile || !out || !storage) {
    throw new Error("Required flags: --history --apps-json --message-file --storage --out")
  }
  return {
    history: resolve(history),
    appsJson: resolve(appsJson),
    messageFile: resolve(messageFile),
    out: resolve(out),
    storage: resolve(storage),
    model: get("--model") ?? "gpt-5.6-luna",
    reasoningEffort: get("--reasoning-effort") ?? "high",
    instance: get("--instance") ?? "dolphin-test",
  }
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

function readJournalAudit(storageDir: string, model: string) {
  const calls: Array<{
    callId: string
    input: number
    output: number
    cacheRead: number
    cacheWrite: number
    usd: number | null
  }> = []
  const transcript: Array<Record<string, unknown>> = []

  for (const file of findSqliteFiles(storageDir)) {
    const db = new Database(file, { readonly: true })
    try {
      const hasTable = db.query("SELECT 1 FROM sqlite_master WHERE type='table' AND name='experimental_events'").get()
      if (!hasTable) continue
      const rows = db.query("SELECT event FROM experimental_events ORDER BY seq").all() as { event: string }[]
      for (const row of rows) {
        const parsed = JSON.parse(row.event)
        const evt = parsed?.event ?? parsed
        if (evt?.type === "TurnRequested") {
          transcript.push({ role: "user", content: evt.text ?? "" })
        } else if (evt?.type === "ModelReturned" && evt.purpose === "inference") {
          const input = evt.usage?.input ?? 0
          const output = evt.usage?.output ?? 0
          const cacheRead = evt.usage?.cacheRead ?? 0
          const cacheWrite = evt.usage?.cacheWrite ?? 0
          const usd = evt.usage?.usd ?? estimateUsd(model, input, cacheRead, output)
          calls.push({ callId: evt.callId, input, output, cacheRead, cacheWrite, usd })
          const assistantMsg: Record<string, unknown> = {
            role: "assistant",
            content: evt.text ?? "",
            usage: {
              input_tokens: input,
              output_tokens: output,
              cached_input_tokens: cacheRead,
              cache_write_tokens: cacheWrite,
              usd,
            },
          }
          if (Array.isArray(evt.toolCalls) && evt.toolCalls.length > 0) {
            assistantMsg.tool_calls = evt.toolCalls.map((tc: any) => ({
              id: tc.callId,
              name: tc.name,
              arguments: tc.input,
            }))
          }
          transcript.push(assistantMsg)
        } else if (evt?.type === "ToolReturned") {
          transcript.push({
            role: "tool",
            tool_call_id: evt.callId,
            name: evt.name,
            content: evt.text ?? "",
          })
        }
      }
    } finally {
      db.close()
    }
  }
  return { calls, transcript }
}

async function main() {
  const args = parseArgs(process.argv.slice(2))
  const apiKey = process.env.OPENAI_API_KEY
  if (!apiKey) throw new Error("OPENAI_API_KEY is not set")

  const historyText = readFileSync(args.history, "utf-8")
  const apps: AppsConfig = JSON.parse(readFileSync(args.appsJson, "utf-8"))
  const userMessage = readFileSync(args.messageFile, "utf-8")

  const systemPrompt = [
    "You are a helpful personal assistant with access to the user's apps.",
    "Complete the user's request accurately using the available tools and the user's complete past conversation history below.",
    "Always use the most recent preferences, contacts, dates, and rules from the history.",
    "",
    "=== USER CONVERSATION HISTORY ===",
    historyText,
  ].join("\n")

  const mcp = new StdioMcpClient(apps)
  const startedAt = Date.now()
  try {
    await mcp.initialize()
    const toolSpecs = await mcp.listTools()

    const definitions: ModelLockData = {
      schema: 2,
      providers: {
        openai: {
          protocol: "openai-responses",
          baseUrl: process.env.OPENAI_BASE_URL ?? "https://api.openai.com/v1",
          env: ["OPENAI_API_KEY"],
        },
      },
      models: [
        {
          provider: "openai",
          model_id: args.model,
          contextWindowTokens: 1_050_000,
          maxOutputTokens: 32_768,
          toolCall: true,
          structuredOutput: true,
          inputModalities: ["text"],
          outputModalities: ["text"],
          options: { reasoning: { effort: args.reasoningEffort } },
          source: "local-bench",
        },
      ],
    }
    const policy = {
      default: { provider: "openai", model_id: args.model },
      allow: [{ provider: "openai", model_ids: [args.model] }],
    }
    const lock = Layer.succeed(ModelLock, modelLockService(definitions, policy))
    const live = liveModelServices({
      credentials: { OPENAI_API_KEY: apiKey },
      timeoutMs: 180_000,
    }).pipe(Layer.provideMerge(lock))

    const toolCatalogLayer = Layer.succeed(ToolCatalog, {
      specs: toolSpecs,
      names: toolSpecs.map(s => s.name),
      nativeTools: {},
      libraries: [],
    })
    const executeToolLayer = ExecuteTool.layer(input => {
      if (input.error !== undefined) return Effect.fail(input.error)
      if (input.value !== undefined) return Effect.succeed(input.value)
      return Effect.tryPromise({
        try: () => mcp.callTool(input.call.name, input.call.input),
        catch: e => (e instanceof Error ? e.message : String(e)),
      }).pipe(
        Effect.flatMap(res => res.isError ? Effect.fail(res.text) : Effect.succeed({ text: res.text })),
      )
    })

    const services = Layer.mergeAll(modelInfo, modelActs, toolCatalogLayer, executeToolLayer).pipe(Layer.provide(live))

    const actor = Actor.make("dolphin-icl", Effect.gen(function* () {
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

    const program = Effect.scoped(Effect.gen(function* () {
      const host = yield* Effect.acquireRelease(
        createBunHost({ actor, actorContext, storage: args.storage, services: () => services }),
        host => host.close.pipe(Effect.orDie),
      )
      const thread = yield* host.allocateRootThread({ instance: args.instance, name: "main" })
      const reply = yield* thread.methods.message({ text: userMessage }, { id: "t1" })
      yield* thread.wait
      return reply.text
    }))

    const exit = await Effect.runPromiseExit(program)
    if (Exit.isFailure(exit)) {
      throw new Error(Cause.pretty(exit.cause))
    }

    const durationMs = Date.now() - startedAt
    const { calls, transcript } = readJournalAudit(args.storage, args.model)
    const totals = calls.reduce(
      (acc, c) => ({
        input: acc.input + c.input,
        output: acc.output + c.output,
        cacheRead: acc.cacheRead + c.cacheRead,
        cacheWrite: acc.cacheWrite + c.cacheWrite,
        usd: acc.usd + (c.usd ?? 0),
      }),
      { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, usd: 0 },
    )

    mkdirSync(dirname(args.out), { recursive: true })
    writeFileSync(args.out, JSON.stringify({
      model: args.model,
      reasoning_effort: args.reasoningEffort,
      reply: exit.value,
      duration_ms: durationMs,
      tool_count: toolSpecs.length,
      calls,
      totals,
      messages: transcript,
    }, null, 2) + "\n")
  } finally {
    await mcp.close()
  }
}

if (import.meta.main) {
  await main()
}
