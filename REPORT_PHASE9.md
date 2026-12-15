# Phase 9 report — memory that compounds

Date: Dec 15, 2026 (build). Design approved by David same day:
profile / episodic / semantic recall, Gemini embeddings,
automatic-but-deletable episodes, explicit-save gate and
personal-route privacy preserved.

## What was built

**SQLite store** (`memory.py`, `data/salvino.db`, gitignored):
`profile(key, value, text, updated)`,
`episodes(id, date, summary, created)`,
`episode_embeddings(episode_id, vector JSON, model)`.
`data/memory.json` facts migrate into `profile` on first run;
the JSON file is kept and kept in sync as a human-readable
backup, never deleted. After migration the DB is
authoritative. `PersonalMemory` keeps its Phase 1.5 API
(`facts`, `get`, `summary`, `remember`) so persona/agent code
did not change shape.

**Episodic memory** (`agent.py`): session exchanges are
tracked separately from the persisted last-8 window. On exit
(command, EOF, Ctrl-C) and on `save today`, the session is
summarized into one episode — daily tier (Gemini → Ollama →
env, never Nemotron, because the transcript is personal)
writes it when available, else `extractive_summary` lists
the topics deterministically. `memory` lists profile +
recent episodes. `forget <text>` previews exact matches and
deletes only on `forget confirm` (`forget cancel` backs
out); there is deliberately no delete tool for the model.

**Semantic recall** (`llm.GeminiEmbedder` + `memory.recall`):
episodes embed on save via Gemini `embedContent`
(`GEMINI_EMBED_MODEL`, default `text-embedding-004`, same
key, Bearer + `x-goog-api-key` together — the AQ-key pattern
live-verified Dec 15). Recall is cosine top-3 with a 0.25
floor; no key / failed embedding / unembedded episodes fall
back to keyword/TF-IDF ranking. The method that answered is
named in the tool result and brain context. No match is an
honest empty, never a forced memory.

**Routing + brain context** (`routing.py`, `brain.py`,
`agent.py`, `tools.py`): past-recall patterns EN+ES ("what
did we decide", "remember when", "¿qué decidimos", "te
acuerdas", …) route `personal` before current-facts, so
"what did we decide about the bitcoin price?" is a memory
question, not a price lookup. Profile + recalled episodes
(`memory.context_for`) are injected on personal/daily
routes, stripped for current/knowledge composition, and
never reach hard/Nemotron (current message only, unchanged).
New read-only tool `recall_memory(query)` — 11 tools total;
exit/photo/record/delete/shell remain non-tools. The
explicit-save gate for profile facts is untouched.

**Evals**: 55 questions (5 new `memory`: seeded episode
recall EN, profile fact, Spanish recall, remember-when,
forget-actually-forgetting). Questions carry a `setup` field
(profile/episodes/forget) the runner applies to the real
store before asking; seeded rows remain afterwards, visible
via `memory`, deletable via `forget`.

## Verification

Hermetic tests in `tests/test_phase9.py` (tmp DB, fake
embedder, fake tiers): migration + JSON backup kept, episode
save/list/describe, forget preview/delete (episode +
profile), extractive summary, semantic ranking, keyword
fallback naming its method, honest empty recall, embedder
headers/parse/model env, recall routing (incl. beating
current-facts words), hard payload contains no memory,
personal recall never reaches Nemotron, current composition
gets no memory, `memory`/`forget`/`save today`/exit-episode
commands, recall tool, eval shape 55 + setup hook.
`tests/conftest.py` now clears `GEMINI_EMBED_MODEL` and
snapshots/deletes `data/salvino.db` per test.

Full suite result is reported with the build handoff
(baseline was 454 passed, 1 skipped after Phase 8.3).

## Honest limits

- Embeddings are only as live as David's Gemini key/model:
  `text-embedding-004` on an AQ. key is wired per the
  documented endpoint + verified header pattern, but the
  first live embed happens on David's machine; until then
  keyword recall is the proven path, and it labels itself.
- Episodes saved before an embedding key existed have no
  vector; recall then uses keyword over all episodes rather
  than mixing methods. (Backfill is a future nicety.)
- Episode summaries from the daily tier are model-written:
  visible and deletable, but David should read them via
  `memory` — a wrong summary is a wrong memory until forgotten.
- Eval memory questions seed the real store; the seeded
  episodes (Bing decision, Gemini headers, university) are
  true facts, and the purple-telescope seed is forgotten by
  its own setup before the question runs.
- Recall is top-3 episodes + profile; no semantic search
  over profile facts, no consolidation/decay yet. Phase 10+
  territory if it earns it.
