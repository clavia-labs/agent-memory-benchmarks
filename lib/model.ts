import { liveModelServices, modelActs, modelInfo } from "@clavia/tardigrade-agent/services/model"
import { ModelLock, modelLockService, type ModelLockData } from "@clavia/tardigrade-model/lock"
import { Layer } from "effect"

export type ModelProtocol = "openai-responses" | "openai-chat-completions" | "anthropic-messages"

export interface ModelLayerOptions {
  readonly modelId: string
  readonly reasoningEffort?: string
  readonly inputModalities?: ReadonlyArray<"text" | "image">
  readonly contextWindowTokens?: number
  readonly maxOutputTokens?: number
  readonly timeoutMs?: number
}

export interface ResolvedConnection {
  readonly providerId: string
  readonly protocol: ModelProtocol
  readonly baseUrl: string
  readonly envName: string
  readonly apiKey: string
}

// resolveConnection reads the generic MODEL_BASE_URL, MODEL_API_KEY, and MODEL_PROTOCOL settings.
export function resolveConnection(): ResolvedConnection {
  const baseUrl = process.env.MODEL_BASE_URL?.trim()
  const apiKey = process.env.MODEL_API_KEY?.trim()
  if (!baseUrl || !apiKey) {
    throw new Error("Set MODEL_BASE_URL and MODEL_API_KEY (optional: MODEL_PROTOCOL=openai-responses|openai-chat-completions|anthropic-messages).")
  }
  const protocol = (process.env.MODEL_PROTOCOL?.trim() || "openai-responses") as ModelProtocol
  const providerId =
    protocol === "anthropic-messages" ? "anthropic" : protocol === "openai-responses" ? "openai" : "custom"
  return { providerId, protocol, baseUrl, envName: "MODEL_API_KEY", apiKey }
}

// createModelLayer builds the Tardigrade ModelLock + liveModelServices layer from the generic provider env vars.
export function createModelLayer(options: ModelLayerOptions) {
  const conn = resolveConnection()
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
