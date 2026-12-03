import { liveModelServices, modelActs, modelInfo } from "@clavia/tardigrade-agent/services/model"
import { ModelLock, modelLockService, type ModelLockData } from "@clavia/tardigrade-model/lock"
import { Layer } from "effect"

export type ModelProtocol = "openai-responses" | "openai-chat-completions" | "anthropic-messages"

export interface ModelLayerOptions {
  readonly modelId: string
  readonly reasoningEffort?: string
  readonly provider?: string
  readonly inputModalities?: ReadonlyArray<"text" | "image">
  readonly contextWindowTokens?: number
  readonly maxOutputTokens?: number
  readonly timeoutMs?: number
}

interface ResolvedConnection {
  readonly providerId: string
  readonly protocol: ModelProtocol
  readonly baseUrl: string
  readonly envName: string
  readonly apiKey: string
}

// resolveConnection picks the generic MODEL_BASE_URL/MODEL_API_KEY override first, then falls back to Anthropic, OpenRouter, or OpenAI.
export function resolveConnection(modelId: string, explicitProvider?: string): ResolvedConnection {
  const customUrl = process.env.MODEL_BASE_URL?.trim()
  const customKey = process.env.MODEL_API_KEY?.trim()
  if (customUrl && customKey) {
    const protocol = (process.env.MODEL_PROTOCOL?.trim() || "openai-chat-completions") as ModelProtocol
    const providerId = protocol === "anthropic-messages" ? "anthropic" : protocol === "openai-responses" ? "openai" : "custom"
    return { providerId, protocol, baseUrl: customUrl, envName: "MODEL_API_KEY", apiKey: customKey }
  }

  const chosen = (explicitProvider ?? process.env.MODEL_PROVIDER)?.trim().toLowerCase()
  const inferAnthropic = chosen === "anthropic" || (!chosen && modelId.startsWith("claude-"))
  const inferOpenRouter = chosen === "openrouter" || (!chosen && modelId.includes("/"))

  if (inferAnthropic) {
    const apiKey = process.env.ANTHROPIC_API_KEY?.trim()
    if (!apiKey) throw new Error("Set ANTHROPIC_API_KEY (or MODEL_BASE_URL + MODEL_API_KEY).")
    return {
      providerId: "anthropic",
      protocol: "anthropic-messages",
      baseUrl: process.env.ANTHROPIC_BASE_URL?.trim() || "https://api.anthropic.com",
      envName: "ANTHROPIC_API_KEY",
      apiKey,
    }
  }

  if (inferOpenRouter) {
    const apiKey = process.env.OPENROUTER_API_KEY?.trim()
    if (!apiKey) throw new Error("Set OPENROUTER_API_KEY (or MODEL_BASE_URL + MODEL_API_KEY).")
    return {
      providerId: "openrouter",
      protocol: "openai-chat-completions",
      baseUrl: process.env.OPENROUTER_BASE_URL?.trim() || "https://openrouter.ai/api/v1",
      envName: "OPENROUTER_API_KEY",
      apiKey,
    }
  }

  const apiKey = process.env.OPENAI_API_KEY?.trim()
  if (!apiKey) throw new Error("Set OPENAI_API_KEY (or MODEL_BASE_URL + MODEL_API_KEY).")
  return {
    providerId: "openai",
    protocol: "openai-responses",
    baseUrl: process.env.OPENAI_BASE_URL?.trim() || "https://api.openai.com/v1",
    envName: "OPENAI_API_KEY",
    apiKey,
  }
}

// createModelLayer builds the Tardigrade ModelLock + liveModelServices layer for any supported provider.
export function createModelLayer(options: ModelLayerOptions) {
  const conn = resolveConnection(options.modelId, options.provider)
  const effort = options.reasoningEffort ?? "medium"
  const modelOptions =
    conn.protocol === "openai-responses"
      ? { reasoning: { effort } }
      : conn.protocol === "anthropic-messages"
        ? {}
        : { reasoning_effort: effort }

  const definitions: ModelLockData = {
    schema: 2,
    providers: {
      [conn.providerId]: {
        protocol: conn.protocol,
        baseUrl: conn.baseUrl,
        env: [conn.envName],
      },
    },
    models: [
      {
        provider: conn.providerId,
        model_id: options.modelId,
        contextWindowTokens: options.contextWindowTokens ?? (conn.protocol === "openai-responses" ? 1_050_000 : 1_000_000),
        maxOutputTokens: options.maxOutputTokens ?? 16_384,
        toolCall: true,
        structuredOutput: true,
        inputModalities: [...(options.inputModalities ?? ["text"])],
        outputModalities: ["text"],
        options: modelOptions,
        source: "local-bench",
      },
    ],
  }
  const policy = {
    default: { provider: conn.providerId, model_id: options.modelId },
    allow: [{ provider: conn.providerId, model_ids: [options.modelId] }],
  }
  const lock = Layer.succeed(ModelLock, modelLockService(definitions, policy))
  const live = liveModelServices({
    credentials: { [conn.envName]: conn.apiKey },
    timeoutMs: options.timeoutMs ?? 300_000,
  }).pipe(Layer.provideMerge(lock))

  return {
    live,
    services: Layer.mergeAll(modelInfo, modelActs).pipe(Layer.provide(live)),
    connection: conn,
  }
}
