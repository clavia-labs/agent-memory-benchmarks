/**
 * LongMemEval V2 ingest entrypoint for Tardigrade `sessions` (with screenshot paths).
 *
 * Reads `tardigrade_trajectories.jsonl` and writes one verbatim SQLite session DB
 * per trajectory under `<storage>/sessions/`, then syncs them into a global
 * FTS5 + SQL index at `<storage>/index.sqlite` at $0 LLM cost.
 */

import { mkdirSync, readFileSync } from "node:fs"
import { join, resolve } from "node:path"
import { syncSessionsToGlobalIndex, writeSessionDb } from "../../../../lib/sessions"

interface TrajectoryState {
  readonly state_index?: number
  readonly step?: number
  readonly url?: string
  readonly action?: unknown
  readonly thought?: string
  readonly observation?: string
  readonly axtree?: string
  readonly accessibility_tree?: string
  readonly screenshot?: string
}

interface TrajectoryRecord {
  readonly id?: string
  readonly trajectory_id?: string
  readonly domain?: string
  readonly environment?: string
  readonly goal?: string
  readonly outcome?: string
  readonly start_url?: string
  readonly states?: readonly TrajectoryState[]
}

function parseArgs(argv: readonly string[]) {
  const get = (flag: string): string | undefined => {
    const idx = argv.indexOf(flag)
    return idx >= 0 ? argv[idx + 1] : undefined
  }
  const storage = get("--storage")
  const trajectories = get("--trajectories")
  if (!storage || !trajectories) {
    throw new Error("Usage: bun ingest.ts --storage <dir> --trajectories <jsonl>")
  }
  return {
    storage: resolve(storage),
    trajectories: resolve(trajectories),
  }
}

function formatStateText(state: TrajectoryState, idx: number): string {
  const stateIdx = state.state_index ?? state.step ?? idx
  const parts: string[] = [`[state_index=${stateIdx}]`]
  if (state.url) parts.push(`url: ${state.url}`)
  if (state.screenshot) parts.push(`screenshot: ${state.screenshot}`)
  if (state.thought) parts.push(`thought: ${state.thought}`)
  if (state.action !== undefined && state.action !== null) {
    const actionStr = typeof state.action === "string" ? state.action : JSON.stringify(state.action)
    parts.push(`action: ${actionStr}`)
  }
  const pageText = state.accessibility_tree ?? state.axtree ?? state.observation
  if (pageText) parts.push(`accessibility_tree: ${pageText}`)
  return parts.join("\n")
}

function main() {
  const { storage, trajectories } = parseArgs(process.argv.slice(2))
  const sessionsDir = join(storage, "sessions")
  const indexPath = join(storage, "index.sqlite")
  mkdirSync(sessionsDir, { recursive: true })

  const lines = readFileSync(trajectories, "utf-8").split("\n").filter(Boolean)
  let sessionIndex = 0
  for (const line of lines) {
    const traj = JSON.parse(line) as TrajectoryRecord
    const tid = traj.trajectory_id ?? traj.id
    if (!tid) continue
    sessionIndex++

    const header = [
      `trajectory_id: ${tid}`,
      traj.domain ? `domain: ${traj.domain}` : "",
      traj.environment ? `environment: ${traj.environment}` : "",
      traj.goal ? `goal: ${traj.goal}` : "",
      traj.outcome ? `outcome: ${traj.outcome}` : "",
      traj.start_url ? `start_url: ${traj.start_url}` : "",
    ].filter(Boolean).join("\n")

    const turns: { role: string; content: string }[] = [{ role: "system", content: header }]
    for (let i = 0; i < (traj.states?.length ?? 0); i++) {
      turns.push({
        role: "assistant",
        content: formatStateText(traj.states![i]!, i),
      })
    }

    writeSessionDb(sessionsDir, {
      sessionIndex,
      sessionId: tid,
      date: traj.environment ?? traj.domain ?? "unknown",
      turns,
    })
  }

  const synced = syncSessionsToGlobalIndex(sessionsDir, indexPath)
  console.log(JSON.stringify({ ok: true, trajectories: sessionIndex, synced }))
}

main()
