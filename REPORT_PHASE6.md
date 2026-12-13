# Salvino — Phase 6 report: "actually think: research, don't dead-end"

**Date:** Nov 28, 2026. **Tests: 414 passed, 1 skipped** (was 394 in v2d).
**Zip:** `salvino-phase6.zip` — same code as v2d plus this phase, no
new install needed.

## Why this phase exists

David ran `python agent.py` with Ollama up for the first time and
reported two things:

1. Salvino told him the date/time was showing **on his glasses** —
   nice framing, but not true: the glasses aren't built yet, this is
   a CLI simulation. The brain was roleplaying hardware that doesn't
   exist.
2. He does **not** want to add formulas one by one. He wants Salvino
   to research on the internet anything he asks — to actually think,
   not just look things up in memory and say error when something is
   missing. Concrete trigger: "what is the formula of a triple
   integral" got FORMULA "I don't know that formula yet" — the
   formula DB lacks it and the Wikipedia search for that phrasing
   found nothing (and that happened while Ollama was down, so the
   LLM never got a chance).

## What changed

### 1. Honest embodiment (`brain.py`, `persona.py`, `llm.py`)

The system prompt used to open "You are Salvino, an AI assistant
living in a pair of smart glasses" and "the lens shows only 1-2
short sentences". It now says the truth:

> You are Salvino, the AI assistant for a pair of AR smart glasses…
> right now you are a software prototype, a terminal simulation on
> the user's laptop. The physical glasses do NOT exist yet: no
> lenses, no HUD display, no camera, no microphone. Nothing you say
> is shown on a lens… Never claim you displayed something, that the
> user is seeing it on their glasses, or that you can see what they
> see. When you answer something you would show, say what the card
> WOULD say on the lens one day.

`persona.py`'s intro ("your assistant on these glasses") and the
ask-path prompt in `llm.py` (`ask_with_reasoning`) carry the same
framing. The persona stays warm and Salvino-like; only the
embodiment claims changed. Goodbye ("Glasses off. See you.") and
the HUD renderer are untouched — the card is still the format the
real lens will use one day.

### 2. Real web research — new `web_search` tool (`web_search.py`, `tools.py`)

The 10th tool in the registry, wired into the brain's
`ToolExecutor` exactly like the other nine (JSON Schema, strict
validation, legacy-dict shims included).

- **Free and keyless:** DuckDuckGo's HTML endpoint
  (`html.duckduckgo.com/html/?q=…`), plain GET with a browser
  User-Agent, parsed with stdlib `html.parser` — no new dependency.
  Result links are DuckDuckGo redirects (`uddg=`); the real URL is
  decoded out.
- **Fallback:** DuckDuckGo Lite (`lite.duckduckgo.com/lite/`) is
  tried when the HTML endpoint returns nothing — DuckDuckGo
  sometimes answers a datacentre IP with a bot challenge instead of
  results (seen live from this VM while building: "Unfortunately,
  bots use DuckDuckGo too…"), and the two endpoints don't always
  block together. The challenge page is detected explicitly.
- **Honest failure, always:** blocked, timeout, dead network, or no
  results all return `found: False` with a plain reason — never
  fabricated results.
- **Results are text, never code:** the model composes an answer
  from titles/snippets/URLs and cites the source. A search result
  can never become a tool call; the text-JSON recovery only accepts
  registered tools (a test proves a fake `run_shell` / `delete_memory`
  call is rejected).

The system prompt now instructs the model: **RESEARCH, don't
dead-end** — when you don't know something, or a tool returned
nothing, call `web_search` first and cite the source; only if the
search also fails do you say so, and say that you searched.
`capabilities.py` lists web research too, so "que funciones tienes?"
includes it.

### 3. No more dead-ends (`agent.py`)

The routing that produced "I don't know that formula yet": the
classifier matched `ask_formula` → formula pipeline → DB miss →
Wikipedia miss → dead-end FORMULA card. Now:

- `_formula_pipeline`: on a miss, the question goes to the LLM brain
  while one is configured — it answers from its own knowledge or
  calls `web_search`. Only with no usable brain does the dead-end
  appear, and it says what was searched ("I checked the formula
  database and Wikipedia, and no LLM brain is configured to research
  further — start Ollama (ollama serve) and ask again"). If the
  brain is configured but failing (Ollama down), it says the brain
  "could not answer" instead.
- `_ask_pipeline`: same principle — the `ask` command never tried
  the brain first, so on a miss it now hands the question to it
  before admitting it doesn't know.
- The formula DB and Wikipedia stay as the fast, sourced first
  tries. **No formula was added by hand** — that was the point.

## Live demo: triple integral (mocked brain + fake web)

In `tests/test_phase6.py::test_brain_researches_after_formula_miss`,
the scripted model calls `get_formula` (miss — triple integral is
NOT in the DB), then calls `web_search`, then answers from the
results, citing the source:

> The triple integral of f over a volume V is ∭_V f(x,y,z) dV,
> computed as the iterated integral ∫∫∫ f(x,y,z) dz dy dx.
> Source: https://en.wikipedia.org/wiki/Triple_integral

The expected wording was written by the test author, not by any
model: volume integral ∭_V f(x,y,z) dV and its iterated form
∫∫∫ f(x,y,z) dz dy dx (with limits) — mathematically right, not a
hallucinated variant. The fall-through is also proved directly:
`test_formula_miss_falls_through_to_brain` (mocked brain answers,
never the dead-end card) and `test_formula_miss_without_llm_is_honest`
(no brain → dead-end, stating what was searched).

## Files changed

- `web_search.py` (new) — DuckDuckGo HTML + Lite search, stdlib only.
- `tools.py` — `web_search` JSON Schema (10th tool).
- `brain.py` — system prompt (honest embodiment + research
  instruction), tool description, text-JSON aliases (`search`,
  `web_search`, `google` → `web_search`), legacy-dict shims.
- `agent.py` — `_web_search` handler in `_brain_executor` and
  `_brain_tools`; fall-through in `_formula_pipeline` and
  `_ask_pipeline`.
- `persona.py` — `PERSONA_INTRO` prototype framing.
- `llm.py` — `ask_with_reasoning` system prompt, same framing.
- `capabilities.py` — web research listed (EN + ES).
- `tests/test_phase6.py` (new, 20 tests) — embodiment, web-search
  parsing/fallback/failure/validation, brain-research loop,
  fall-through (with/without LLM, with failing brain), safety.
- `tests/test_phase5_v2.py` — tool-count assertion 9 → 10.
- `README.md` — Phase 6 section, test count 394 → 414.

## Test results (this VM)

- Full suite: **414 passed, 1 skipped in ~6s** (was 394).
- With a simulated Ollama environment
  (`OLLAMA_BASE_URL=http://localhost:11434`, fake keys set):
  **414 passed, 1 skipped in ~6s** — the hermetic fixture still
  holds; no test touches a real provider.
- Environment note: this VM's system python3 lost pytest after a
  VM replacement; the suite was run with the venv at
  `/tmp/venv-salvino` (pytest + sympy + pillow). No project files
  were changed for that.

## What still needs real-Ollama validation (David's machine)

1. **The research loop, live.** Ask the triple integral question
   with Ollama running and see whether llama3.2:3b actually calls
   `web_search` after the formula miss — a 3B model sometimes
   answers from its own weights instead of calling the tool, or
   calls the wrong one. Paste what it does.
2. **DuckDuckGo from his home IP.** The HTML endpoint may behave
   differently from a residential IP than from this VM (which got
   the bot challenge); if the HTML endpoint is challenged at home,
   the Lite fallback should still answer. If both are blocked,
   Salvino says so honestly — report it and a third source can be
   added.
3. **Latency.** A research round is model call → search → model
   call; watch how long a researched answer takes on the RTX 3050.

## How to run (Windows, nothing new to install)

```powershell
cd C:\Users\David\Downloads\salvino-phase6
python -m pytest -q
# Expected: 414 passed, 3 skipped (2 Linux-only .sh tests + scikit-learn)
```

Then, in a second PowerShell window (Ollama must be running for
the brain — the tests don't need it, the agent does):

```powershell
ollama serve
```

And in the first window:

```powershell
python agent.py
```

Try: `what is the formula of a triple integral?` — with Ollama up
it should research and answer with a source instead of "I don't
know that formula yet". Also try `what is the capital of Burkina
Faso?` or anything else not in the database, and `que funciones
tienes?` (web research is now listed).
