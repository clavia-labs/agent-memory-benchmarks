import { Schema } from "effect"
import { Rpc } from "effect/rpc"
import { Library, MethodDescription, MethodHints } from "@clavia/tardigrade-libraries/library"

const Seq = Schema.Int.check(Schema.isGreaterThanOrEqualTo(0), Schema.isLessThanOrEqualTo(Number.MAX_SAFE_INTEGER))
const readOnly = { readOnlyHint: true, openWorldHint: false }
const Entry = Schema.Struct({ slug: Schema.NonEmptyString, title: Schema.NonEmptyString, summary: Schema.String })
const Page = Schema.Struct({ ...Entry.fields, body: Schema.NonEmptyString, links: Schema.Array(Schema.NonEmptyString), sources: Schema.Array(Seq) })
const Note = Schema.Struct({ seq: Seq, text: Schema.NonEmptyString })
const list = Rpc.make("list", {
  payload: Schema.Struct({ offset: Seq }),
  success: Schema.Struct({ entries: Schema.Array(Entry), nextOffset: Schema.NullOr(Seq), limit: Schema.Int }),
  error: Schema.String,
}).annotate(MethodDescription, "List wiki page titles and summaries. Start at offset zero and continue from nextOffset.").annotate(MethodHints, readOnly)
const read = Rpc.make("read", { payload: Schema.Struct({ slug: Schema.NonEmptyString }), success: Page, error: Schema.String })
  .annotate(MethodDescription, "Open a Markdown page. Links are page slugs, and sources are sequence numbers in the attached journal.").annotate(MethodHints, readOnly)
const search = Rpc.make("search", {
  payload: Schema.Struct({ query: Schema.NonEmptyString }),
  success: Schema.Struct({ hits: Schema.Array(Entry), more: Schema.Boolean, limit: Schema.Int }),
  error: Schema.String,
}).annotate(MethodDescription, "Find wiki pages using SQLite FTS5 MATCH syntax.").annotate(MethodHints, readOnly)
const links = Rpc.make("links", {
  payload: Schema.Struct({ slug: Schema.NonEmptyString }),
  success: Schema.Struct({ outgoing: Schema.Array(Schema.String), incoming: Schema.Array(Schema.String) }),
  error: Schema.String,
}).annotate(MethodDescription, "Browse outgoing page links and backlinks.").annotate(MethodHints, readOnly)
const note = Rpc.make("note", { payload: Note, success: Note, error: Schema.String })
  .annotate(MethodDescription, "Leave a short note for the dreamer about an existing event in the current journal. Pass its sequence number and explain what is worth revisiting.")
const notes = Rpc.make("notes", {
  payload: Schema.Struct({ from: Seq, through: Seq }),
  success: Schema.Struct({ notes: Schema.Array(Note), nextFrom: Schema.NullOr(Seq), limit: Schema.Int }),
  error: Schema.String,
}).annotate(MethodDescription, "Read notes in an inclusive journal sequence range. Continue from nextFrom when present.").annotate(MethodHints, readOnly)
const write = Rpc.make("write", { payload: Page, success: Entry, error: Schema.String })
  .annotate(MethodDescription, "Create or replace a wiki page, including its links and journal citations. Resolve citations against the journal before writing.")
const setIndex = Rpc.make("set_index", { payload: Schema.Struct({ slugs: Schema.Array(Schema.NonEmptyString) }), success: Schema.Array(Entry), error: Schema.String })
  .annotate(MethodDescription, "Publish the complete ordered list of top-level topic pages. Use concise, descriptive titles for the injected map. Link to detailed pages from their topic pages. If the map exceeds its byte budget, shorten titles or group related topics under broader pages.")

const readers = [list, read, search, links] as const

// wiki gives the answering agent read access and lets it attach notes to journal events.
export const wiki = Library.make("wiki", ...readers, note)

// wikiDreamer gives a dreaming session access to notes and wiki edits.
export const wikiDreamer = Library.make("wiki", ...readers, notes, write, setIndex)

export type WikiPage = typeof Page.Type
