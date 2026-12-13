import { useState, type FormEvent } from "react";
import { GarlicError, addMemory, searchMemory } from "@/lib/garlic/client";
import { uid } from "@/lib/garlic/format";
import { useGarlic } from "@/lib/garlic/store";
import type { MemoryHit } from "@/lib/garlic/types";

export function MemoryPanel() {
  const notes = useGarlic((state) => state.notes);
  const hits = useGarlic((state) => state.hits);
  const setHits = useGarlic((state) => state.setHits);
  const searching = useGarlic((state) => state.searching);
  const setSearching = useGarlic((state) => state.setSearching);
  const addNote = useGarlic((state) => state.addNote);
  const link = useGarlic((state) => state.link);
  const baseUrl = useGarlic((state) => state.baseUrl);
  const token = useGarlic((state) => state.token);
  const [query, setQuery] = useState("");
  const [text, setText] = useState("");
  const [tags, setTags] = useState("");
  const [error, setError] = useState("");

  async function onSearch(event: FormEvent) {
    event.preventDefault();
    const q = query.trim();
    setSearching(true);
    setError("");
    const local: MemoryHit[] = notes
      .filter((note) => !q || `${note.text} ${note.tags} ${note.category}`.toLowerCase().includes(q.toLowerCase()))
      .map((note) => ({
        id: note.id,
        title: note.category,
        snippet: note.text,
        category: note.tags || note.category,
        source: "phone" as const,
      }));
    let remote: MemoryHit[] = [];
    if (link === "live" && q) {
      try {
        remote = await searchMemory(baseUrl, token, q, 8);
      } catch (err) {
        setError(err instanceof GarlicError ? err.message : "RAG search failed.");
      }
    }
    setHits(q || link !== "live" ? [...remote, ...local] : local);
    setSearching(false);
  }

  async function onAdd(event: FormEvent) {
    event.preventDefault();
    const body = text.trim();
    if (!body) return;
    addNote({ id: uid(), text: body, category: "note", tags: tags.trim(), at: Date.now() });
    setText("");
    setTags("");
    if (link === "live") {
      try {
        await addMemory(baseUrl, token, body, "note", tags.trim());
      } catch (err) {
        setError(err instanceof GarlicError ? err.message : "Hub did not store the note. It is still on this phone.");
      }
    }
  }

  const shown: MemoryHit[] = hits.length
    ? hits
    : notes.map((note) => ({
        id: note.id,
        title: note.category,
        snippet: note.text,
        category: note.tags || "phone",
        source: "phone" as const,
      }));

  return (
    <div className="flex h-full min-h-0 flex-col gap-4 overflow-y-auto px-3 py-4">
      <div>
        <h2 className="font-sans text-xl font-semibold text-balance">Memory</h2>
        <p className="mt-1 text-sm text-pretty text-muted">
          Hub search hits SQLite FTS5. Notes taken while the hub is dark stay on this phone.
        </p>
      </div>
      <form onSubmit={onSearch} className="flex gap-2">
        <label className="sr-only" htmlFor="rag-q">
          Search memory
        </label>
        <input
          id="rag-q"
          value={query}
          onChange={(event) => setQuery(event.target.value)}
          placeholder="Search RAG and phone notes"
          className="min-h-11 min-w-0 flex-1 rounded-md border border-line bg-surface px-3 text-base text-fg outline-none focus:border-primary"
        />
        <button type="submit" className="min-h-11 rounded-md bg-primary px-4 font-mono text-xs tracking-wide text-bg">
          {searching ? "…" : "Search"}
        </button>
      </form>
      {error ? <p className="font-mono text-xs text-accent">{error}</p> : null}
      <ul className="flex flex-col gap-2">
        {shown.map((hit) => (
          <li key={`${hit.source}-${hit.id}`} className="rounded-md border border-line bg-surface-2 p-3">
            <p className="font-mono text-xs tracking-wide text-primary">
              {hit.source === "hub" ? "HUB" : "PHONE"} · {hit.category}
              {hit.score != null ? ` · ${hit.score.toFixed(2)}` : ""}
            </p>
            <p className="mt-1 text-sm text-pretty text-fg">{hit.snippet}</p>
          </li>
        ))}
      </ul>
      <form onSubmit={onAdd} className="mt-auto flex flex-col gap-2 border-t border-line pt-4">
        <h3 className="font-sans text-base font-semibold">Add a note</h3>
        <label className="sr-only" htmlFor="note-body">
          Note
        </label>
        <textarea
          id="note-body"
          value={text}
          onChange={(event) => setText(event.target.value)}
          rows={3}
          placeholder="Field note, path, observation"
          className="min-h-20 rounded-md border border-line bg-surface px-3 py-2 text-base text-fg outline-none focus:border-primary"
        />
        <div className="flex gap-2">
          <label className="sr-only" htmlFor="note-tags">
            Tags
          </label>
          <input
            id="note-tags"
            value={tags}
            onChange={(event) => setTags(event.target.value)}
            placeholder="tags"
            className="min-h-11 min-w-0 flex-1 rounded-md border border-line bg-surface px-3 text-base text-fg outline-none focus:border-primary"
          />
          <button type="submit" className="min-h-11 rounded-md border border-line px-4 font-mono text-xs tracking-wide text-fg">
            Keep
          </button>
        </div>
      </form>
    </div>
  );
}
