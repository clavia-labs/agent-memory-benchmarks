import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs"
import { join, resolve } from "node:path"

const REPO_ROOT = resolve(import.meta.dir, "..")
const TMP = "/tmp/amb-mock-smoke"
rmSync(TMP, { recursive: true, force: true })
mkdirSync(TMP, { recursive: true })

let totalRequests = 0
let totalToolCallsIssued = 0

function sseEvent(event: string, data: unknown): string {
  return `event: ${event}\ndata: ${JSON.stringify(data)}\n\n`
}

function buildResponsesPayload(body: any) {
  const input: any[] = Array.isArray(body.input) ? body.input : []
  const tools: any[] = Array.isArray(body.tools) ? body.tools : []
  const hasToolResult = input.some((item: any) => item?.type === "function_call_output")
  const respId = `resp_mock_${++totalRequests}`
  const model = body.model ?? "gpt-6-luna"

  // On turn 1, issue a real tool call to the first safe read-only tool
  if (!hasToolResult && tools.length > 0) {
    const preferred =
      tools.find((t: any) => t.name === "sessions_list") ??
      tools.find((t: any) => t.name === "log_describe") ??
      tools.find((t: any) => t.name === "sessions_search") ??
      tools[0]

    const toolName: string = preferred.name
    const args =
      toolName === "sessions_search" || toolName === "log_search"
        ? JSON.stringify({ query: "dentist" })
        : JSON.stringify({})

    const callId = `call_mock_${totalRequests}`
    const itemId = `fc_mock_${totalRequests}`
    totalToolCallsIssued++

    const fcItem = {
      id: itemId,
      type: "function_call",
      call_id: callId,
      name: toolName,
      arguments: args,
      status: "completed",
    }
    const response = {
      id: respId,
      object: "response",
      created_at: Math.floor(Date.now() / 1000),
      status: "completed",
      model,
      output: [fcItem],
      usage: {
        input_tokens: 120,
        output_tokens: 25,
        total_tokens: 145,
        input_tokens_details: { cached_tokens: 0 },
        output_tokens_details: { reasoning_tokens: 0 },
      },
    }
    return { response, kind: "tool_call" as const, fcItem }
  }

  // On turn 2 (after real tool execution), return final answer
  const msgId = `msg_mock_${totalRequests}`
  const wantsLmeV2Json = JSON.stringify(body).includes("memory_markdown")
  const text = wantsLmeV2Json
    ? JSON.stringify({ memory_markdown: "Dr. Chen on Market St in San Francisco.", trajectory_spans: [] })
    : "Dr. Chen on Market St in San Francisco."
  const msgItem = {
    id: msgId,
    type: "message",
    role: "assistant",
    status: "completed",
    content: [{ type: "output_text", text, annotations: [] }],
  }
  const response = {
    id: respId,
    object: "response",
    created_at: Math.floor(Date.now() / 1000),
    status: "completed",
    model,
    output: [msgItem],
    usage: {
      input_tokens: 220,
      output_tokens: 18,
      total_tokens: 238,
      input_tokens_details: { cached_tokens: 0 },
      output_tokens_details: { reasoning_tokens: 0 },
    },
  }
  return { response, kind: "message" as const, msgItem, text }
}

const server = Bun.serve({
  hostname: "127.0.0.1",
  port: 0,
  async fetch(req) {
    const url = new URL(req.url)
    if (req.method === "POST" && url.pathname.endsWith("/responses")) {
      const body = await req.json()
      const built = buildResponsesPayload(body)
      if (!body.stream) {
        return Response.json(built.response)
      }

      const chunks: string[] = []
      chunks.push(
        sseEvent("response.created", {
          type: "response.created",
          response: { ...built.response, status: "in_progress", output: [] },
        })
      )
      if (built.kind === "tool_call") {
        chunks.push(
          sseEvent("response.output_item.added", {
            type: "response.output_item.added",
            output_index: 0,
            item: { ...built.fcItem, arguments: "", status: "in_progress" },
          })
        )
        chunks.push(
          sseEvent("response.function_call_arguments.delta", {
            type: "response.function_call_arguments.delta",
            item_id: built.fcItem.id,
            output_index: 0,
            delta: built.fcItem.arguments,
          })
        )
        chunks.push(
          sseEvent("response.function_call_arguments.done", {
            type: "response.function_call_arguments.done",
            item_id: built.fcItem.id,
            output_index: 0,
            arguments: built.fcItem.arguments,
          })
        )
        chunks.push(
          sseEvent("response.output_item.done", {
            type: "response.output_item.done",
            output_index: 0,
            item: built.fcItem,
          })
        )
      } else {
        chunks.push(
          sseEvent("response.output_item.added", {
            type: "response.output_item.added",
            output_index: 0,
            item: { ...built.msgItem, content: [], status: "in_progress" },
          })
        )
        chunks.push(
          sseEvent("response.content_part.added", {
            type: "response.content_part.added",
            item_id: built.msgItem.id,
            output_index: 0,
            content_index: 0,
            part: { type: "output_text", text: "", annotations: [] },
          })
        )
        chunks.push(
          sseEvent("response.output_text.delta", {
            type: "response.output_text.delta",
            item_id: built.msgItem.id,
            output_index: 0,
            content_index: 0,
            delta: built.text,
          })
        )
        chunks.push(
          sseEvent("response.output_text.done", {
            type: "response.output_text.done",
            item_id: built.msgItem.id,
            output_index: 0,
            content_index: 0,
            text: built.text,
          })
        )
        chunks.push(
          sseEvent("response.output_item.done", {
            type: "response.output_item.done",
            output_index: 0,
            item: built.msgItem,
          })
        )
      }
      chunks.push(
        sseEvent("response.completed", {
          type: "response.completed",
          response: built.response,
        })
      )

      return new Response(chunks.join(""), {
        headers: { "content-type": "text/event-stream", "cache-control": "no-cache" },
      })
    }
    return new Response("Not found", { status: 404 })
  },
})

const env = {
  ...process.env,
  MODEL_API_KEY: "mock-key",
  MODEL_BASE_URL: `http://127.0.0.1:${server.port}/v1`,
  MODEL_PROTOCOL: "openai-responses",
}

async function runCheck(label: string, cmd: string[]) {
  console.log(`\n--- ${label} ---`)
  const proc = Bun.spawn(cmd, { cwd: REPO_ROOT, env, stdio: ["ignore", "pipe", "pipe"] })
  const [stdout, stderr, exitCode] = await Promise.all([
    new Response(proc.stdout).text(),
    new Response(proc.stderr).text(),
    proc.exited,
  ])
  if (exitCode !== 0) {
    console.error("STDOUT:", stdout)
    console.error("STDERR:", stderr)
    throw new Error(`${label} failed with exit ${exitCode}`)
  }
  console.log(stdout.trim().split("\n").slice(-5).join("\n"))
}

try {
  // 1. LongMemEval V1 (sessions)
  const lmeV1Dataset = join(TMP, "lme_v1_sample.json")
  writeFileSync(
    lmeV1Dataset,
    JSON.stringify([
      {
        question_id: "q_smoke_1",
        question_type: "single-session-user",
        question: "Who is my dentist in San Francisco?",
        question_date: "2026/11/10 (Tue) 10:00",
        answer: "Dr. Chen",
        haystack_dates: ["2026/11/01 (Sun) 09:00"],
        haystack_session_ids: ["sess_001"],
        haystack_sessions: [
          [
            { role: "user", content: "My dentist in San Francisco is Dr. Chen on Market St." },
            { role: "assistant", content: "Got it, Dr. Chen on Market St." },
          ],
        ],
      },
    ])
  )
  const lmeV1Out = join(TMP, "out_lme_v1")
  await runCheck("1. LongMemEval V1 (sessions)", [
    "bun",
    "run",
    "eval:lme-v1:sessions",
    "--",
    "--dataset",
    lmeV1Dataset,
    "--split",
    "s",
    "--model",
    "gpt-6-luna",
    "--reasoning-effort",
    "low",
    "--limit",
    "1",
    "--out",
    lmeV1Out,
  ])
  const lmeV1Runs = readdirSync(join(lmeV1Out, "runs")).filter((f) => f.endsWith(".json"))
  if (lmeV1Runs.length !== 1) throw new Error(`Expected 1 LME-V1 run file, got ${lmeV1Runs.length}`)
  const lmeV1Rec = JSON.parse(readFileSync(join(lmeV1Out, "runs", lmeV1Runs[0]), "utf8"))
  console.log("LME-V1 hypothesis:", lmeV1Rec.hypothesis, "| calls:", lmeV1Rec.allCalls?.length ?? lmeV1Rec.calls)

  // 2. BEAM (log)
  const beamDir = join(TMP, "beam_sample")
  const beamExportedDir = join(beamDir, "exported")
  mkdirSync(beamExportedDir, { recursive: true })
  writeFileSync(
    join(beamExportedDir, "conv_1.json"),
    JSON.stringify({
      conversation_id: "1",
      turns: [
        { seq: 1, plan: "1,1", batch: 1, timeAnchor: "2026-11-01", role: "user", content: "My dentist in San Francisco is Dr. Chen on Market St." },
        { seq: 2, plan: "1,1", batch: 1, timeAnchor: "2026-11-01", role: "assistant", content: "Got it, Dr. Chen on Market St." },
      ],
      questions: [
        {
          qid: "1_information_extraction_000",
          question: "Who is my dentist in San Francisco?",
          ideal_response: "Dr. Chen",
          rubric: ["Mentions Dr. Chen"],
          category: "information_extraction",
        },
      ],
    })
  )
  const beamOut = join(TMP, "out_beam")
  await runCheck("2. BEAM (log + prompt-v2)", [
    "bun",
    "run",
    "eval:beam:log",
    "--",
    "--data-dir",
    beamExportedDir,
    "--model",
    "gpt-6-luna",
    "--reasoning-effort",
    "low",
    "--prompt-v2",
    "--conv-limit",
    "1",
    "--q-limit",
    "1",
    "--out",
    beamOut,
  ])
  const beamRuns = readdirSync(join(beamOut, "runs")).filter((f) => f.endsWith(".json"))
  if (beamRuns.length !== 1) throw new Error(`Expected 1 BEAM run file, got ${beamRuns.length}`)
  const beamRec = JSON.parse(readFileSync(join(beamOut, "runs", beamRuns[0]), "utf8"))
  console.log("BEAM hypothesis:", beamRec.hypothesis, "| calls:", beamRec.allCalls?.length ?? beamRec.calls)

  // 3. LongMemEval V2 (ingest + query)
  const lmeV2Traj = join(TMP, "lme_v2_traj.jsonl")
  writeFileSync(
    lmeV2Traj,
    JSON.stringify({
      trajectory_id: "traj_001",
      user_intent: "Book dentist Dr. Chen in San Francisco",
      timestamp: "2026-11-01T10:00:00Z",
      steps: [
        {
          state_index: 0,
          url: "https://example.com/dentist",
          action: "click(1)",
          accessibility_tree: "Dr. Chen Dental Office, Market St, San Francisco",
        },
      ],
    }) + "\n"
  )
  const lmeV2Base = join(TMP, "lme_v2_base")
  const lmeV2Sandbox = join(TMP, "lme_v2_sandbox")
  mkdirSync(lmeV2Sandbox, { recursive: true })
  writeFileSync(
    join(lmeV2Sandbox, "question.json"),
    JSON.stringify({ question_id: "q_smoke_1", question: "Who is my dentist in San Francisco?" })
  )
  const lmeV2Out = join(TMP, "lme_v2_out.json")
  await runCheck("3a. LongMemEval V2 (ingest)", [
    "bun",
    "run",
    "eval:lme-v2:ingest",
    "--",
    "--trajectories",
    lmeV2Traj,
    "--storage",
    lmeV2Base,
  ])
  await runCheck("3b. LongMemEval V2 (query)", [
    "bun",
    "run",
    "eval:lme-v2:query",
    "--",
    "--base",
    lmeV2Base,
    "--sandbox",
    lmeV2Sandbox,
    "--out",
    lmeV2Out,
    "--policy",
    JSON.stringify({ model: "gpt-6-luna", reasoningEffort: "low" }),
  ])
  if (!existsSync(lmeV2Out)) throw new Error("Missing LME-V2 output JSON")
  const lmeV2Rec = JSON.parse(readFileSync(lmeV2Out, "utf8"))
  console.log("LME-V2 memory_markdown:", lmeV2Rec.memory_markdown, "| trajectory events:", lmeV2Rec.tardigrade_report?.trajectory?.length ?? lmeV2Rec.trajectory?.length)

  console.log(`\nALL MOCK END-TO-END TESTS PASSED! (total mock LLM calls: ${totalRequests}, real tool calls executed: ${totalToolCallsIssued})`)
} finally {
  server.stop(true)
  rmSync(TMP, { recursive: true, force: true })
}
