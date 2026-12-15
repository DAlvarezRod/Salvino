# Salvino Phase 8 — eval set + research loop

Dec 15, 2026. Design approved by David same day. Phase 7 was
live-validated hours earlier (Bitcoin search + cited Gemini
answer, deterministic date, contamination dead).

## Why

"Salvino got smarter" was a feeling. Phase 8 makes it a tracked
score, and makes research read sources instead of snippets.

## What was built

- `evals/questions.json` — 50 fixed questions: dates 8, current
  facts 10, knowledge 10, personal 6, conversation 8 (multi-turn
  sequences, last answer graded; includes Bitcoin-then-date
  contamination and topic switches), hard 8. EN+ES mix. Each:
  id, category, question, expected_route, checks
  (contains_any, requires_source, forbidden).
- `evals/run_evals.py` — runs the set through the real pipeline
  (Agent brain + executor + memory), grades route / source /
  expected terms / forbidden terms, measures latency, prints
  X/50 by category with failures and slowest questions, appends
  a dated record to `evals/history.json`.
  CLI: `python -m evals.run_evals [--category X] [--limit N]
  [--no-history]`. Dates grade offline; other categories use
  live tiers from env and fail honestly when none is configured.
- `web_search.py` research loop — after searching, opens the top
  2 result URLs (stdlib urllib, 8s timeout, 300KB cap, HTML
  stripped of scripts/nav/chrome, 1200-char excerpt), reports
  each source with its date when found, or blocked/timed out
  with the snippet as fallback. Money-figure disagreement
  between the two sources is noted with both values. Results
  gain `excerpt` / `date` / `read_error`. `read_sources=False`
  keeps the old snippet-only behavior. Page text is data, never
  instructions, never executed.
- `tests/test_phase8.py` — 13 hermetic tests: set shape and
  router agreement, grading pass/failure modes, runner scoring
  + history + crash-is-failure, research fetch mocked,
  disagreement note (and no note when agreeing), blocked-source
  fallback, timeout honesty.

## Verification

442 passed, 1 skipped (429 baseline + 13 new). Offline smoke:
`python -m evals.run_evals --category dates --no-history` →
8/8, slowest 0.007s. No live tiers/search were run from the
build VM — first full score is David's run on the Victus.

## David's first eval

Branch, extract, pytest (expect 442 passed, 3 skipped on
Windows), PR, merge. Then, with keys in env:

    python -m evals.run_evals

Predict the score first. The dated record lands in
evals/history.json — commit it; that file is the scoreboard.

## Honest limits

- Grading is programmatic: route/source/terms/forbidden. It
  cannot judge answer quality beyond that; a fluent wrong answer
  with the right keywords passes. The set measures regressions,
  not wisdom.
- Knowledge questions require a cited source — daily-tier
  answers from model memory will fail those on purpose. That is
  the research standard David set in Phase 6, now enforced.
- Disagreement detection covers prominent $ figures only.
- Fetching arbitrary pages: some sites block bots (403) — noted
  honestly, snippet fallback, never fabricated.

## Phase 8.1 — knowledge routing (Dec 15, 2026)
First eval 45/50, knowledge 6/10 (no source cited, Spanish term misses).
Knowledge questions now route deterministically: formula DB first for
formula asks, else web_search forced, compose citing source in the
question's language. Expected: knowledge 9-10/10 on re-run.

## Phase 8.2 — Wikipedia-first knowledge (Dec 15, 2026)

The 8.1 re-run scored 43/50 (knowledge 4/10, current 10/10):
DuckDuckGo answered back-to-back eval searches with a bot
check, and knowledge — forced to search — honestly failed
("I searched, but found nothing reliable"). The honesty design
worked; the search provider was the bottleneck.

Fix, approved by David (Wikipedia-first):

- Knowledge route: formula DB first (unchanged), then
  Wikipedia — topic extracted deterministically
  (`routing.knowledge_topic`, EN+ES scaffolding stripped),
  edition follows the question's language
  (`WikipediaProvider.ask(..., language="es")` tries Spanish
  Wikipedia first), answer composed from the extract citing
  the Wikipedia URL, in the question's language. Wikipedia
  miss -> the 8.1 web_search path, unchanged. Current facts
  still search directly.
- `web_search`: a blocked search (challenge page or HTTP
  403/429) waits 2s (`sleep`/`retry_delay` injectable) and
  retries exactly once before failing honestly. Non-blocked
  failures do not retry.
- Eval runner pacing: `--delay` (default 1.5s) between
  search-hitting questions (current/knowledge routes,
  including conversation turns); tests use delay=0 / fake
  sleep.

Expected on re-run: knowledge recovers toward 9-10/10, total
toward 48+/50 — the scoreboard will say.

## Phase 8.3 — Bing replaces DuckDuckGo (Dec 15, 2026)

The 8.2 re-run scored 39/50: knowledge 10/10 (Wikipedia-first
fully worked), personal 6/6, hard 8/8 — but current facts
0/10. DuckDuckGo's bot check had flagged David's IP after
three eval runs in one evening; every current-facts search
honestly failed ("I searched, but found nothing reliable").
The score trail is the evidence: 45 -> 43 -> 39/50, with the
drop entirely in search-dependent categories.

David's decision: remove DuckDuckGo entirely rather than keep
it as a fallback that never answers. Replacement, verified
keyless from the build VM before building: Bing HTML
(`https://www.bing.com/search?q=...`, browser User-Agent,
200, results in `li.b_algo` blocks). Brave answered 429 and
Mojeek 403 to the same check — not viable.

What changed:

- `web_search.py`: DuckDuckGo HTML/Lite providers deleted.
  Bing parser (`_BingParser`): `b_algo` blocks only, `h2>a`
  title, first `b_caption` paragraph as snippet. Title links
  are `bing.com/ck/a` redirects whose `u=` parameter is
  `a1` + base64url(real URL) — decoded so citations and the
  research loop use the real source URL; Bing-internal or
  undecodable links are dropped, never cited. Challenge-page
  detection retargeted at Bing's ("solve the challenge",
  captcha, unusual traffic). Public interface and result
  shape unchanged (title/url/snippet/excerpt/date/read_error,
  research-loop source reading, disagreement note, honest
  failure, retry-once backoff on 403/429/challenge — error
  now names the provider: "Bing blocked the search...").
- `SEARCH_PROVIDERS`: minimal provider list (name, URL
  builder, parser class), Bing the only entry — the next
  provider is one dict, no search-logic surgery. A single
  free provider is a single point of failure; this is where
  the second one will land.
- Provider name updated everywhere it was user/model-facing
  (tool description, system prompt, agent docstring).
  Historical mentions stay in the Phase 6/8.1/8.2 notes.
- Tests: hermetic Bing fixtures incl. `ck/a` redirects in
  `tests/test_phase6.py` / `tests/test_phase8.py`, redirect
  decode cases (valid, direct, internal, broken), challenge
  retry-then-honest-failure, provider-list shape.

Expected on re-run: current facts recover toward 9-10/10,
total toward 48+/50 — the scoreboard will say.
