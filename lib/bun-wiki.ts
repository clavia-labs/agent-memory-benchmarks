import { Database } from "bun:sqlite"
import { wiki, wikiDreamer, type WikiPage } from "./wiki"
import { Effect, Layer } from "effect"

export const DEFAULT_WIKI_POLICY = {
  maxIndexBytes: 4_096,
  maxPageChars: 8_000,
  maxSummaryChars: 180,
  maxNoteChars: 600,
  maxSearchChars: 512,
  maxSearchResults: 12,
  maxListResults: 20,
  maxNoteResults: 25,
}

export type WikiPolicy = { readonly [K in keyof typeof DEFAULT_WIKI_POLICY]: number }

export interface BunWikiOptions {
  readonly filename: string
  readonly hasEvent: (seq: number) => boolean
  readonly policy?: Partial<WikiPolicy>
}

type Entry = Pick<WikiPage, "slug" | "title" | "summary">
type Note = { readonly seq: number; readonly text: string }
type StoredPage = Entry & { readonly body: string; readonly sources: string }

function requireLength(value: string, max: number, field: string) {
  if (value.length > max) throw new Error(`${field} exceeds the ${max} character limit`)
}

function operation<A>(run: () => A) {
  return Effect.try({ try: run, catch: error => error instanceof Error ? error.message : String(error) })
}

// bunWiki scopes a SQLite wiki to a single journal whose event sequences it can validate.
export function bunWiki({ filename, hasEvent, policy: overrides }: BunWikiOptions) {
  const policy = { ...DEFAULT_WIKI_POLICY, ...overrides }
  for (const [name, limit] of Object.entries(policy)) {
    if (!Number.isSafeInteger(limit) || limit < 1) throw new Error(`${name} must be a positive integer`)
  }
  const db = new Database(filename)
  db.exec(`
    PRAGMA foreign_keys = ON;
    CREATE TABLE IF NOT EXISTS wiki_pages (
      slug TEXT PRIMARY KEY, title TEXT NOT NULL, summary TEXT NOT NULL, body TEXT NOT NULL, sources TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS wiki_links (
      source TEXT NOT NULL REFERENCES wiki_pages(slug), target TEXT NOT NULL, PRIMARY KEY (source, target)
    );
    CREATE INDEX IF NOT EXISTS wiki_backlinks ON wiki_links(target, source);
    CREATE TABLE IF NOT EXISTS wiki_notes (
      seq INTEGER PRIMARY KEY, text TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS wiki_index (
      position INTEGER PRIMARY KEY, slug TEXT NOT NULL UNIQUE REFERENCES wiki_pages(slug)
    );
    CREATE VIRTUAL TABLE IF NOT EXISTS wiki_fts USING fts5(slug UNINDEXED, title, summary, body);
  `)

  const index = () => db.query<Entry, []>(
    "SELECT p.slug, p.title, p.summary FROM wiki_index i JOIN wiki_pages p USING (slug) ORDER BY i.position",
  ).all()
  const indexText = (entries = index()) => {
    if (entries.length === 0) return ""
    const lines = entries.map(({ slug, title, summary }) => {
      const cleanTitle = title.trim().replace(/\s+/g, " ")
      const cleanSummary = summary.trim().replace(/\s+/g, " ")
      return cleanSummary ? `- ${slug} | ${cleanTitle}: ${cleanSummary}` : `- ${slug} | ${cleanTitle}`
    })
    const text = ["Wiki topics (open a slug with wiki.read, or browse all pages with wiki.list):", ...lines].join("\n")
    const bytes = Buffer.byteLength(text, "utf8")
    if (bytes > policy.maxIndexBytes) throw new Error(`Wiki topic map uses ${bytes} of ${policy.maxIndexBytes} allowed bytes. Shorten titles or summaries, or group related topics.`)
    return text
  }
  const readLinks = (slug: string) => ({
    outgoing: db.query<{ target: string }, [string]>("SELECT target FROM wiki_links WHERE source = ? ORDER BY target").all(slug).map(row => row.target),
    incoming: db.query<{ source: string }, [string]>("SELECT source FROM wiki_links WHERE target = ? ORDER BY source").all(slug).map(row => row.source),
  })
  const requireEvent = (seq: number) => {
    if (!hasEvent(seq)) throw new Error(`Journal event ${seq} does not exist`)
  }
  const read = (slug: string): WikiPage => {
    const page = db.query<StoredPage, [string]>("SELECT * FROM wiki_pages WHERE slug = ?").get(slug)
    if (!page) throw new Error(`Wiki page ${slug} does not exist`)
    return { ...page, links: readLinks(slug).outgoing, sources: JSON.parse(page.sources) }
  }

  const write = db.transaction((page: WikiPage): Entry => {
    const { slug, title, summary, body, sources, links } = page
    if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) throw new Error("Page slugs use lowercase letters, digits and hyphens")
    requireLength(title, policy.maxSummaryChars, "Title")
    requireLength(summary, policy.maxSummaryChars, "Summary")
    requireLength(body, policy.maxPageChars, "Page")
    for (const seq of sources) requireEvent(seq)

    db.run(`INSERT INTO wiki_pages VALUES (?, ?, ?, ?, ?) ON CONFLICT(slug) DO UPDATE SET
      title = excluded.title, summary = excluded.summary, body = excluded.body, sources = excluded.sources`,
      [slug, title, summary, body, JSON.stringify([...new Set(sources)])])
    db.run("DELETE FROM wiki_links WHERE source = ?", [slug])
    for (const target of new Set(links)) db.run("INSERT INTO wiki_links VALUES (?, ?)", [slug, target])
    db.run("DELETE FROM wiki_fts WHERE slug = ?", [slug])
    db.run("INSERT INTO wiki_fts VALUES (?, ?, ?, ?)", [slug, title, summary, body])
    if (db.query("SELECT 1 FROM wiki_index WHERE slug = ?").get(slug)) indexText()
    return { slug, title, summary }
  })

  const setIndex = db.transaction((slugs: readonly string[]) => {
    db.run("DELETE FROM wiki_index")
    slugs.forEach((slug, position) => db.run("INSERT INTO wiki_index VALUES (?, ?)", [position, slug]))
    const entries = index()
    indexText(entries)
    return entries
  })

  const readers = {
    list: ({ offset }: { offset: number }) => operation(() => {
      const entries = db.query<Entry, [number, number]>(
        "SELECT slug, title, summary FROM wiki_pages ORDER BY slug LIMIT ? OFFSET ?",
      ).all(policy.maxListResults + 1, offset)
      return { entries: entries.slice(0, policy.maxListResults), nextOffset: entries.length > policy.maxListResults ? offset + policy.maxListResults : null, limit: policy.maxListResults }
    }),
    read: ({ slug }: { slug: string }) => operation(() => read(slug)),
    search: ({ query }: { query: string }) => operation(() => {
      requireLength(query, policy.maxSearchChars, "Search query")
      const hits = db.query<Entry, [string, number]>(
        "SELECT slug, title, summary FROM wiki_fts WHERE wiki_fts MATCH ? ORDER BY rank, slug LIMIT ?",
      ).all(query, policy.maxSearchResults + 1)
      return { hits: hits.slice(0, policy.maxSearchResults), more: hits.length > policy.maxSearchResults, limit: policy.maxSearchResults }
    }),
    links: ({ slug }: { slug: string }) => operation(() => readLinks(slug)),
  }

  return {
    policy,
    index,
    indexText: () => indexText(),
    close: () => db.close(),
    reader: Layer.succeed(wiki, {
      ...readers,
      note: ({ seq, text }) => operation(() => {
        requireEvent(seq)
        const trimmed = text.trim()
        if (!trimmed) throw new Error("Note text is empty")
        requireLength(trimmed, policy.maxNoteChars, "Note")
        db.run("INSERT INTO wiki_notes VALUES (?, ?) ON CONFLICT(seq) DO UPDATE SET text = excluded.text", [seq, trimmed])
        return { seq, text: trimmed }
      }),
    }),
    dreamer: Layer.succeed(wikiDreamer, {
      ...readers,
      notes: ({ from, through }) => operation(() => {
        const notes = db.query<Note, [number, number, number]>(
          "SELECT seq, text FROM wiki_notes WHERE seq BETWEEN ? AND ? ORDER BY seq LIMIT ?",
        ).all(from, through, policy.maxNoteResults + 1)
        return { notes: notes.slice(0, policy.maxNoteResults), nextFrom: notes[policy.maxNoteResults]?.seq ?? null, limit: policy.maxNoteResults }
      }),
      write: page => operation(() => write(page)),
      set_index: ({ slugs }) => operation(() => setIndex(slugs)),
    }),
  }
}
