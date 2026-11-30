/**
 * Multi-session raw-log Tardigrade library with global sync export.
 *
 * Each session owns its own SQLite database (`sessions/<session_id>.sqlite`)
 * storing verbatim turns. A deterministic global sync export tails each
 * session DB past `watermarks(session_id, indexed_seq)` into `index.sqlite`
 * (sessions metadata + turns + SQLite FTS5 `porter unicode61`) at $0 LLM cost.
 */

import { Library, MethodDescription, MethodHints } from "@clavia/tardigrade-libraries/library"
import { Database } from "bun:sqlite"
import { Effect, Layer, Schema } from "effect"
import { Rpc } from "effect/rpc"
import { mkdirSync, readdirSync } from "node:fs"
import { join } from "node:path"

export interface MultiSessionLogPolicy {
  readonly maxListResults: number
  readonly maxSearchResults: number
  readonly maxReadTurns: number
  readonly maxSqlRows: number
  readonly maxRecordChars: number
  readonly maxQueryChars: number
  readonly maxSnippetTokens: number
}

export const DEFAULT_MULTI_SESSION_LOG_POLICY: MultiSessionLogPolicy = {
  maxListResults: 50,
  maxSearchResults: 25,
  maxReadTurns: 60,
  maxSqlRows: 100,
  maxRecordChars: 32_768,
  maxQueryChars: 8_192,
  maxSnippetTokens: 32,
}

export interface SessionTurnInput {
  readonly role: string
  readonly content: string
}

export interface SessionRecordInput {
  readonly sessionIndex: number
  readonly sessionId: string
  readonly date: string
  readonly turns: readonly SessionTurnInput[]
}

const NonNegInt = Schema.Int.check(Schema.isGreaterThanOrEqualTo(0))
const PosInt = Schema.Int.check(Schema.isGreaterThanOrEqualTo(1))

const PolicySchema = Schema.Struct({
  maxListResults: PosInt,
  maxSearchResults: PosInt,
  maxReadTurns: PosInt,
  maxSqlRows: PosInt,
  maxRecordChars: PosInt,
  maxQueryChars: PosInt,
  maxSnippetTokens: PosInt,
})

const list = Rpc.make("list", {
  payload: Schema.Struct({
    fromDate: Schema.optionalKey(Schema.NullOr(Schema.String)),
    toDate: Schema.optionalKey(Schema.NullOr(Schema.String)),
    cursor: Schema.optionalKey(Schema.NullOr(NonNegInt)),
    limit: Schema.optionalKey(Schema.NullOr(PosInt)),
  }),
  success: Schema.Struct({
    totalSessions: NonNegInt,
    sessions: Schema.Array(Schema.Struct({
      sessionIndex: PosInt,
      sessionId: Schema.String,
      date: Schema.String,
      turnCount: NonNegInt,
      preview: Schema.String,
    })),
    nextCursor: Schema.Union([NonNegInt, Schema.Null]),
    policy: PolicySchema,
  }),
  error: Schema.String,
}).annotate(MethodDescription, "List past conversation sessions in chronological order with sessionIndex, sessionId, date, turnCount, and a short first-turn preview. Optionally filter by fromDate/toDate (YYYY/MM/DD prefix comparison) or paginate with cursor and limit.")
  .annotate(MethodHints, { readOnlyHint: true, openWorldHint: false })

const search = Rpc.make("search", {
  payload: Schema.Struct({
    query: Schema.NonEmptyString,
    sessionIds: Schema.optionalKey(Schema.NullOr(Schema.Array(Schema.String))),
    fromDate: Schema.optionalKey(Schema.NullOr(Schema.String)),
    toDate: Schema.optionalKey(Schema.NullOr(Schema.String)),
    role: Schema.optionalKey(Schema.NullOr(Schema.Literals(["user", "assistant"]))),
    limit: Schema.optionalKey(Schema.NullOr(PosInt)),
  }),
  success: Schema.Struct({
    hits: Schema.Array(Schema.Struct({
      sessionId: Schema.String,
      sessionIndex: PosInt,
      date: Schema.String,
      seq: NonNegInt,
      role: Schema.String,
      score: Schema.Finite,
      snippet: Schema.String,
      truncated: Schema.Boolean,
    })),
    more: Schema.Boolean,
    policy: PolicySchema,
  }),
  error: Schema.String,
}).annotate(MethodDescription, "Full-text search across all past session logs using SQLite FTS5 MATCH syntax (porter unicode61 tokenizer; supports quoted phrases, AND, OR, NOT, prefix*). Lower scores rank better. Optionally filter by sessionIds, fromDate, toDate, or role. Use sessions_read with sessionId and seq to read surrounding context.")
  .annotate(MethodHints, { readOnlyHint: true, openWorldHint: false })

const read = Rpc.make("read", {
  payload: Schema.Struct({
    sessionId: Schema.NonEmptyString,
    fromSeq: Schema.optionalKey(Schema.NullOr(NonNegInt)),
    toSeq: Schema.optionalKey(Schema.NullOr(NonNegInt)),
    limit: Schema.optionalKey(Schema.NullOr(PosInt)),
  }),
  success: Schema.Struct({
    sessionId: Schema.String,
    sessionIndex: PosInt,
    date: Schema.String,
    turnCount: NonNegInt,
    turns: Schema.Array(Schema.Struct({
      seq: NonNegInt,
      role: Schema.String,
      content: Schema.String,
      truncated: Schema.Boolean,
    })),
    more: Schema.Boolean,
    policy: PolicySchema,
  }),
  error: Schema.String,
}).annotate(MethodDescription, "Read verbatim turns directly from a single session's SQLite database. Optionally specify fromSeq and toSeq (0-based turn indices) to read a window around a search hit.")
  .annotate(MethodHints, { readOnlyHint: true, openWorldHint: false })

const query = Rpc.make("query", {
  payload: Schema.Struct({
    sql: Schema.NonEmptyString,
  }),
  success: Schema.Struct({
    text: Schema.String,
    truncated: Schema.Boolean,
    moreRows: Schema.Boolean,
    policy: PolicySchema,
  }),
  error: Schema.String,
}).annotate(MethodDescription, "Execute one read-only SQLite SELECT over the global synced session index. Available tables: sessions(session_id, session_index, date, turn_count, preview) and turns(session_id, session_index, date, seq, role, content). Useful for chronological sorting, counting, date-range scans, or LIKE queries.")
  .annotate(MethodHints, { readOnlyHint: true, openWorldHint: false })

export const multiSessionLog = Library.make("sessions", list, search, read, query)

function safeSessionFilename(sessionIndex: number, sessionId: string): string {
  const prefix = String(sessionIndex).padStart(4, "0")
  return `${prefix}_${sessionId.replace(/[^a-zA-Z0-9._-]/g, "_")}.sqlite`
}

function clip(text: string, maxChars: number): { readonly text: string; readonly truncated: boolean } {
  if (text.length <= maxChars) return { text, truncated: false }
  return { text: text.slice(0, maxChars), truncated: true }
}

// writeSessionDb persists one session's verbatim turns into its own SQLite database.
export function writeSessionDb(sessionsDir: string, session: SessionRecordInput): string {
  mkdirSync(sessionsDir, { recursive: true })
  const dbPath = join(sessionsDir, safeSessionFilename(session.sessionIndex, session.sessionId))
  const db = new Database(dbPath)
  try {
    db.run("PRAGMA journal_mode = OFF")
    db.run("PRAGMA synchronous = OFF")
    db.run(`
      CREATE TABLE IF NOT EXISTS session_meta (
        session_id TEXT PRIMARY KEY,
        session_index INTEGER NOT NULL,
        date TEXT NOT NULL,
        turn_count INTEGER NOT NULL
      )
    `)
    db.run(`
      CREATE TABLE IF NOT EXISTS turns (
        seq INTEGER PRIMARY KEY,
        role TEXT NOT NULL,
        content TEXT NOT NULL
      )
    `)
    const insertMeta = db.prepare(
      "INSERT OR REPLACE INTO session_meta (session_id, session_index, date, turn_count) VALUES (?, ?, ?, ?)",
    )
    const insertTurn = db.prepare("INSERT OR REPLACE INTO turns (seq, role, content) VALUES (?, ?, ?)")
    const tx = db.transaction(() => {
      insertMeta.run(session.sessionId, session.sessionIndex, session.date, session.turns.length)
      for (let i = 0; i < session.turns.length; i++) {
        const turn = session.turns[i]!
        insertTurn.run(i, turn.role, turn.content)
      }
    })
    tx()
  } finally {
    db.close()
  }
  return dbPath
}

// syncSessionsToGlobalIndex incrementally exports new turns from per-session DBs into index.sqlite.
export function syncSessionsToGlobalIndex(sessionsDir: string, indexPath: string): {
  readonly syncedSessions: number
  readonly syncedTurns: number
} {
  const indexDb = new Database(indexPath)
  let syncedSessions = 0
  let syncedTurns = 0
  try {
    indexDb.run("PRAGMA journal_mode = OFF")
    indexDb.run("PRAGMA synchronous = OFF")
    indexDb.run(`
      CREATE TABLE IF NOT EXISTS watermarks (
        session_id TEXT PRIMARY KEY,
        indexed_seq INTEGER NOT NULL
      ) WITHOUT ROWID
    `)
    indexDb.run(`
      CREATE TABLE IF NOT EXISTS sessions (
        session_id TEXT PRIMARY KEY,
        session_index INTEGER NOT NULL,
        date TEXT NOT NULL,
        turn_count INTEGER NOT NULL,
        preview TEXT NOT NULL,
        db_file TEXT NOT NULL
      )
    `)
    indexDb.run(`
      CREATE TABLE IF NOT EXISTS turns (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        session_index INTEGER NOT NULL,
        date TEXT NOT NULL,
        seq INTEGER NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        UNIQUE(session_id, seq)
      )
    `)
    indexDb.run(`
      CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
        content,
        content='turns',
        content_rowid='id',
        tokenize='porter unicode61'
      )
    `)

    const getWatermark = indexDb.prepare("SELECT indexed_seq FROM watermarks WHERE session_id = ?")
    const setWatermark = indexDb.prepare(
      "INSERT INTO watermarks (session_id, indexed_seq) VALUES (?, ?) ON CONFLICT(session_id) DO UPDATE SET indexed_seq = excluded.indexed_seq",
    )
    const upsertSession = indexDb.prepare(
      "INSERT OR REPLACE INTO sessions (session_id, session_index, date, turn_count, preview, db_file) VALUES (?, ?, ?, ?, ?, ?)",
    )
    const insertTurn = indexDb.prepare(
      "INSERT OR IGNORE INTO turns (session_id, session_index, date, seq, role, content) VALUES (?, ?, ?, ?, ?, ?)",
    )
    const insertFts = indexDb.prepare("INSERT INTO turns_fts (rowid, content) VALUES (?, ?)")

    const files = readdirSync(sessionsDir).filter(f => f.endsWith(".sqlite")).sort()
    const syncTx = indexDb.transaction(() => {
      for (const file of files) {
        const sdb = new Database(join(sessionsDir, file), { readonly: true })
        try {
          const meta = sdb.query("SELECT session_id, session_index, date, turn_count FROM session_meta LIMIT 1").get() as {
            session_id: string
            session_index: number
            date: string
            turn_count: number
          } | null
          if (!meta) continue

          const wm = getWatermark.get(meta.session_id) as { indexed_seq: number } | null
          const lastSeq = wm ? wm.indexed_seq : -1
          const newTurns = sdb.query("SELECT seq, role, content FROM turns WHERE seq > ? ORDER BY seq").all(lastSeq) as {
            seq: number
            role: string
            content: string
          }[]
          if (newTurns.length === 0 && wm !== null) continue

          const firstTurn = sdb.query("SELECT role, content FROM turns ORDER BY seq LIMIT 1").get() as {
            role: string
            content: string
          } | null
          const preview = firstTurn ? clip(`${firstTurn.role}: ${firstTurn.content}`, 160).text : ""
          upsertSession.run(meta.session_id, meta.session_index, meta.date, meta.turn_count, preview, file)

          let maxSeq = lastSeq
          for (const turn of newTurns) {
            const res = insertTurn.run(meta.session_id, meta.session_index, meta.date, turn.seq, turn.role, turn.content)
            if (res.changes > 0) {
              insertFts.run(Number(res.lastInsertRowid), turn.content)
              syncedTurns++
            }
            if (turn.seq > maxSeq) maxSeq = turn.seq
          }
          setWatermark.run(meta.session_id, maxSeq)
          syncedSessions++
        } finally {
          sdb.close()
        }
      }
    })
    syncTx()
  } finally {
    indexDb.close()
  }
  return { syncedSessions, syncedTurns }
}

// multiSessionLogLayer implements multiSessionLog over per-session DBs and the synced global index.
export function multiSessionLogLayer(
  sessionsDir: string,
  indexPath: string,
  overrides: Partial<MultiSessionLogPolicy> = {},
) {
  const policy: MultiSessionLogPolicy = { ...DEFAULT_MULTI_SESSION_LOG_POLICY, ...overrides }
  return Layer.succeed(multiSessionLog, {
    list: (input) => Effect.try({
      try: () => {
        const db = new Database(indexPath, { readonly: true })
        try {
          const where: string[] = []
          const params: (string | number)[] = []
          if (input.fromDate) {
            where.push("date >= ?")
            params.push(input.fromDate)
          }
          if (input.toDate) {
            where.push("date <= ?")
            params.push(`${input.toDate}\uffff`)
          }
          const clause = where.length ? `WHERE ${where.join(" AND ")}` : ""
          const totalRow = db.query(`SELECT COUNT(*) AS cnt FROM sessions ${clause}`).get(...params) as { cnt: number }
          const cursor = input.cursor ?? 0
          const limit = Math.min(input.limit ?? policy.maxListResults, policy.maxListResults)
          const rows = db.query(
            `SELECT session_index, session_id, date, turn_count, preview FROM sessions ${clause} ORDER BY session_index LIMIT ? OFFSET ?`,
          ).all(...params, limit, cursor) as {
            session_index: number
            session_id: string
            date: string
            turn_count: number
            preview: string
          }[]
          const nextCursor = cursor + rows.length < totalRow.cnt ? cursor + rows.length : null
          return {
            totalSessions: totalRow.cnt,
            sessions: rows.map(r => ({
              sessionIndex: r.session_index,
              sessionId: r.session_id,
              date: r.date,
              turnCount: r.turn_count,
              preview: r.preview,
            })),
            nextCursor,
            policy,
          }
        } finally {
          db.close()
        }
      },
      catch: String,
    }),

    search: (input) => Effect.try({
      try: () => {
        if (input.query.length > policy.maxQueryChars) {
          throw new Error(`Query exceeds maxQueryChars ${policy.maxQueryChars}`)
        }
        const db = new Database(indexPath, { readonly: true })
        try {
          const where: string[] = ["turns_fts MATCH ?"]
          const params: (string | number)[] = [input.query]
          if (input.sessionIds && input.sessionIds.length > 0) {
            where.push(`t.session_id IN (${input.sessionIds.map(() => "?").join(", ")})`)
            params.push(...input.sessionIds)
          }
          if (input.fromDate) {
            where.push("t.date >= ?")
            params.push(input.fromDate)
          }
          if (input.toDate) {
            where.push("t.date <= ?")
            params.push(`${input.toDate}\uffff`)
          }
          if (input.role) {
            where.push("t.role = ?")
            params.push(input.role)
          }
          const limit = Math.min(input.limit ?? policy.maxSearchResults, policy.maxSearchResults)
          const rows = db.query(`
            SELECT
              t.session_id,
              t.session_index,
              t.date,
              t.seq,
              t.role,
              bm25(turns_fts) AS score,
              snippet(turns_fts, 0, '[', ']', '...', ${policy.maxSnippetTokens}) AS snippet
            FROM turns_fts
            JOIN turns t ON t.id = turns_fts.rowid
            WHERE ${where.join(" AND ")}
            ORDER BY score
            LIMIT ?
          `).all(...params, limit + 1) as {
            session_id: string
            session_index: number
            date: string
            seq: number
            role: string
            score: number
            snippet: string
          }[]
          const more = rows.length > limit
          const hits = rows.slice(0, limit).map(r => {
            const clipped = clip(r.snippet, policy.maxRecordChars)
            return {
              sessionId: r.session_id,
              sessionIndex: r.session_index,
              date: r.date,
              seq: r.seq,
              role: r.role,
              score: Number.isFinite(r.score) ? r.score : 0,
              snippet: clipped.text,
              truncated: clipped.truncated,
            }
          })
          return { hits, more, policy }
        } finally {
          db.close()
        }
      },
      catch: String,
    }),

    read: (input) => Effect.try({
      try: () => {
        const indexDb = new Database(indexPath, { readonly: true })
        let dbFile: string
        try {
          const row = indexDb.query("SELECT db_file FROM sessions WHERE session_id = ?").get(input.sessionId) as { db_file: string } | null
          if (!row) throw new Error(`Unknown sessionId: ${input.sessionId}`)
          dbFile = row.db_file
        } finally {
          indexDb.close()
        }
        const sdb = new Database(join(sessionsDir, dbFile), { readonly: true })
        try {
          const meta = sdb.query("SELECT session_id, session_index, date, turn_count FROM session_meta LIMIT 1").get() as {
            session_id: string
            session_index: number
            date: string
            turn_count: number
          }
          const fromSeq = input.fromSeq ?? 0
          const toSeq = input.toSeq ?? meta.turn_count
          const limit = Math.min(input.limit ?? policy.maxReadTurns, policy.maxReadTurns)
          const rows = sdb.query(
            "SELECT seq, role, content FROM turns WHERE seq >= ? AND seq <= ? ORDER BY seq LIMIT ?",
          ).all(fromSeq, toSeq, limit + 1) as { seq: number; role: string; content: string }[]
          const more = rows.length > limit
          let remainingChars = policy.maxRecordChars
          const turns = rows.slice(0, limit).map(r => {
            const budget = Math.max(256, remainingChars)
            const clipped = clip(r.content, budget)
            remainingChars = Math.max(0, remainingChars - clipped.text.length)
            return { seq: r.seq, role: r.role, content: clipped.text, truncated: clipped.truncated }
          })
          return {
            sessionId: meta.session_id,
            sessionIndex: meta.session_index,
            date: meta.date,
            turnCount: meta.turn_count,
            turns,
            more,
            policy,
          }
        } finally {
          sdb.close()
        }
      },
      catch: String,
    }),

    query: (input) => Effect.try({
      try: () => {
        const sqlText = input.sql.trim()
        if (sqlText.length > policy.maxQueryChars) {
          throw new Error(`SQL exceeds maxQueryChars ${policy.maxQueryChars}`)
        }
        if (!/^(SELECT|WITH)\b/i.test(sqlText)) {
          throw new Error("Only read-only SELECT or WITH queries are allowed")
        }
        const db = new Database(indexPath, { readonly: true })
        try {
          const allRows = db.query(sqlText).all() as Record<string, unknown>[]
          const moreRows = allRows.length > policy.maxSqlRows
          const rows = allRows.slice(0, policy.maxSqlRows)
          const columns = rows.length > 0 ? Object.keys(rows[0]!) : []
          const serialized = JSON.stringify({ columns, rows })
          const clipped = clip(serialized, policy.maxRecordChars)
          return {
            text: clipped.text,
            truncated: clipped.truncated,
            moreRows,
            policy,
          }
        } finally {
          db.close()
        }
      },
      catch: String,
    }),
  })
}
