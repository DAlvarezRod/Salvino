# Salvino Phase 5 v2 — Technical Report: Native LLM Function Calling

Date: Nov 16, 2026. Author: Vannevar (Muse) for David Esteban Álvarez Rodriguez.
Project: `~/workspace/smart-glasses-agent/` — the Salvino software prototype.
Status: **implemented and verified with mocked providers. No live Ollama
call was made here — no Ollama runs on this VM and no key was set.**

## 0. What this phase is

Phase 5 (v1) made the LLM the primary brain, but it spoke to the model
in a text protocol of its own invention (`CALL: <tool> <args>`, parsed
with a regex), and it only handled mañana/ayer relative dates. David
then gave a precise spec: rebuild the brain on **native Ollama function
calling** — JSON Schemas, an explicit registry of authorised tools,
strict validation, a real tool loop — on his HP Victus (Ryzen 5 8645HS,
16 GB DDR5, RTX 3050 6 GB VRAM), with no paid services. This report
documents that rebuild.

## 1. Backup + inspection (Step 0)

- **Backup (before any code changed):**
  `~/workspace/smart-glasses-agent-backup-phase5/` — a full copy of the
  project as it was at the end of Phase 5 v1 (300 tests passing),
  excluding `__pycache__` / `.pytest_cache`.
- **Interfaces inspected** (all read before changing code):
  - `agent.py` — `Agent.handle()` routing, `_brain_tools()` (dict of
    string-callables), `_brain_pipeline()`, `_formula_result()`,
    `_date_time_pipeline()`, `_ask_pipeline()`, `_math_pipeline()`.
  - `llm.py` — providers return `{"answer", "detail", "source",
    "source_url", "provider", "found", "error"}`; `chat(messages)`
    is the reasoner interface; `default_llm_provider()` priority
    Ollama → Gemini → OpenAI → None.
  - `reasoning.py` — TF-IDF classifier, `classify()` returns
    `{"intent", "confidence", "matched_words", "scores", "backend",
    "sentiment"}`; threshold 0.5.
  - `dispatcher.py` — five stages (wake word → exact → prefix →
    fuzzy single-word → unknown); exit exact-only via
    `language.is_exit_text()`.
  - `conversation.py` — last 6 exchanges, `history()` in LLM
    message format, `record(question, answer)`.
  - `memory.py` — `PersonalMemory` with `get` / `summary` /
    `remember`; seeded only with David's given facts.
  - `empathy.py` — `sentiment_score`, `detect_feelings`,
    `compose_empathy` (bilingual, composed not templated).
  - `persona.py` — `greet()` (bilingual), `respond_personal()`.
  - `language.py` — `detect_language`, `SPANISH_MARKERS` /
    `SPANISH_KEEP_WORDS`, `now_bogota()`, `format_date` /
    `format_time`, `date_shift()` (days only), `format_relative_date()`.
- **Interfaces changed, and why:**
  - `conversation.py`: `MAX_EXCHANGES` 6 → **8** (spec: context
    strategy is the last 8 exchanges); `record()` now skips an exact
    duplicate of the previous exchange (spec: avoid duplicating
    messages). Two old tests were updated to the new documented rule
    (see §6).
  - `brain.py`: fully rewritten (native loop); `reason()` gained
    `memory_facts` and `memory_save_authorized` parameters; the
    legacy `CALL:` path is kept only for `chat()`-only providers.
  - `llm.py`: added `chat_with_tools(messages, tools)` to
    `OllamaProvider` and `EnvLLMProvider` (Gemini inherits it);
    added `llm_timeout()` (`SALVINO_LLM_TIMEOUT`, default 60s).
  - `language.py`: added "dias", "anos", "meses", "semanas",
    "horas", "minutos", "hace", "dentro" to `SPANISH_MARKERS` and
    `SPANISH_KEEP_WORDS` — two real bugs the new tests caught
    ("¿y dentro de 80 días?" and "¿y hace 32 años?" were detected
    as English and answered in English).
  - `agent.py`: added `_brain_executor()` and
    `_explicit_memory_request()`; `_brain_pipeline()` now passes
    the executor + memory facts + authorisation flag. `_brain_tools()`
    is unchanged (legacy path + old tests still use it).
  - No other module's public interface changed. `reasoning.py`,
    `dispatcher.py`, `memory.py`, `empathy.py`, `persona.py`,
    `formulas.py`, `math_solver.py`, `translate.py`, `vision.py`,
    `camera.py`, `voice.py`, `phone_client.py`, `capabilities.py`,
    `learning.py`, `spell.py`, `hud.py`, `config.py` are untouched.

## 2. Architecture (Step 1–4)

```
typed input / mic ──► dispatcher.parse_command()   (program control:
                      explicit commands, exact-only exit)
                    ──► Agent.handle()
                      ──► brain.reason()           (brain.py: REASONS)
                            │  system + history (last 8) + memory
                            │  ──► provider.chat_with_tools(msgs, TOOL_SCHEMAS)
                            │        Ollama /api/chat  |  Gemini/OpenAI /chat/completions
                            ▼
                      ──► tools.ToolExecutor       (tools.py: EXECUTES)
                            │  validate args vs JSON Schema → run ONE
                            │  authorised tool → {"found","kind","hud","detail"}
                            ▼
                      ──► "tool" role message ──► model composes final answer
                    ──► HUD card + DETAIL (agent.py: I/O)
```

- **Tool registry (`tools.py`, new).** 9 tools, each a JSON Schema:
  `get_datetime`, `date_shift`, `calculate_math`, `ask_wikipedia`,
  `get_formula`, `translate`, `get_capabilities`, `get_memory`,
  `save_memory`. `AUTHORIZED_TOOLS` is the only set that may ever
  run. `exit`, `take_photo`, `record`, `delete_memory`, and any
  shell command are not tools and can never be called by the model.
- **Validation (`tools.validate_arguments`).** Strict: unknown tool /
  unknown property / wrong type / missing required / enum / range /
  pattern / empty string are all rejected with a specific error,
  and the error is sent back to the model as a `tool` message so it
  can correct itself. `bool` is not accepted as `integer`.
- **Execution cycle.** System prompt (persona + tools + today's real
  date + memory facts) + user message + last 8 exchanges → model
  answers directly or returns structured `tool_calls` → Python
  validates + executes only the authorised function → result as a
  `tool` role message → model composes the final answer. Max
  `SALVINO_MAX_TOOL_ITERATIONS` tool rounds (default 5); then the
  last real tool result is the answer. Timeout `SALVINO_LLM_TIMEOUT`
  (default 60s). Any failure (Ollama down, timeout, malformed tool
  call, invalid arguments) returns `found: False` and the agent
  falls back to the deterministic components — Salvino never crashes.
- **Date tools.** `get_datetime` and `date_shift` are computed
  inside the executor (stdlib `datetime` + `calendar` + `ZoneInfo`
  America/Bogota). `date_shift` takes a signed amount in days /
  weeks / months / years from an optional base date (default today):
  leap years clamp (2024-02-29 + 1 year → 2025-02-28), month ends
  clamp (Jan 31 + 1 month → Feb 28, Feb 29 in a leap year).
  Verified with `date -d` during the build — never hardcoded:
  - "¿Qué día es mañana?" → **martes 17 de noviembre de 2026**
  - "¿Qué fecha fue hace 32 años?" → **miércoles 16 de noviembre de 1994**
  - "¿Qué fecha será dentro de 80 días?" → **jueves 4 de febrero de 2027**
- **Context (`conversation.py`).** Strategy, stated exactly: last 8
  full exchanges kept (16 messages to the LLM); older dropped; only
  question + short answer kept (no keys, no DETAIL blocks); exact
  duplicate consecutive exchanges not recorded twice. Follow-ups
  ("¿y mañana?", "¿y hace 32 años?", "¿y en inglés?") resolve from
  that history — no per-question condition exists anywhere.
- **Memory (`memory.py` + gate).** Persistent facts stay separate
  from temporal context; the brain receives both separately.
  `save_memory` runs ONLY when the user explicitly asked
  ("recuerda que…", "remember that…", "remember this") — detected
  by `_explicit_memory_request()` in `agent.py` and enforced by
  `ToolExecutor`, i.e. in the program, not in the prompt. A test
  proves an inferred fact ("I like jazz", mentioned in passing)
  is NOT saved. The LLM must ask first when it inferred something.
- **Emotions.** Interpreted and composed by the LLM when one is
  configured (positive, negative, and ambiguous). `empathy.py`
  remains only as the deterministic no-LLM fallback, labelled as
  simulated empathy.
- **Model selection (env only).** Priority: Ollama → Gemini →
  OpenAI → deterministic fallback. `OLLAMA_BASE_URL` (default
  `http://localhost:11434`), `OLLAMA_MODEL` / `LLM_MODEL` (default
  `llama3.2:3b`), `GEMINI_API_KEY` (gemini-2.5-flash via Google's
  OpenAI-compatible endpoint), `OPENAI_API_KEY` / `LLM_API_KEY`.
- **Hardware fit.** `llama3.2:3b` (~2 GB) fits comfortably in the
  RTX 3050's 6 GB VRAM with room for context. 7–8B (~4–5 GB
  quantised) would load but leaves little headroom and spills to
  CPU on long contexts; 13B+ will not fit and runs on CPU, far too
  slow for glasses. Nothing here depends on a paid service.
- **Separation for the future.** `brain.py` reasons, `tools.py`
  executes, `agent.py` does I/O, `llm.py` transports. Voice
  recognition, computer vision, iPhone communication, and
  monocular HUD rendering can integrate later without redesigning
  the brain: they are new providers / tools behind the same
  interfaces. **No hardware modules were modified — there are
  none in the CLI prototype; the HUD is still the terminal
  renderer simulating the lens.**

## 3. David's vision list — mapped honestly

| # | What David asked for | Status after this phase |
|---|---|---|
| 1 | Understand natural conversations without programming every question | **Done** — the LLM reasons over any input; zero per-question conditions; the classifier is fallback only |
| 2 | Talk to you and recognise when you're speaking to it | **Partial** — wake word is still typed ("hey Salvino" as text); real on-device wake-word detection is a future phase |
| 3 | Have context-aware conversations | **Done** — last 8 exchanges + memory facts reach the model; follow-up chains verified in tests |
| 4 | Store information about you and use it when relevant | **Done, gated** — `get_memory` / `save_memory` tools; storage only with explicit authorisation |
| 5 | Use the camera to interpret what you're seeing | **Partial** — `look` is basic image facts (format, size, colours); no VLM yet — a vision tool is a future phase |
| 6 | Search the internet and run tools | **Done** — Wikipedia tool + 8 more tools via native function calling |
| 7 | Take initiative when an important event occurs | **Not done** — proactivity (reminders, event-driven nudges) is a future phase; nothing in this phase initiates |
| 8 | Operate from glasses with mic, camera, audio | **Partial** — CLI simulation only; mic/camera/audio are simulated or optional (`listen` needs Whisper/SpeechRecognition) |
| 9 | Display information on a HUD, if a screen is added later | **Partial** — terminal HUD renderer enforces the 3×40 card discipline; no real lens rendering yet |

## 4. Files changed / added

- **New:** `tools.py`, `tests/test_phase5_v2.py` (89 tests),
  `REPORT_PHASE5.md` (this file).
- **Changed:** `brain.py` (rewritten — native loop), `llm.py`
  (`chat_with_tools` ×2, `llm_timeout()`, `parse_openai_tool_calls`),
  `agent.py` (`_brain_executor`, `_explicit_memory_request`,
  `_brain_pipeline` rewired), `conversation.py` (cap 6→8, dedupe),
  `language.py` (Spanish markers: dias/anos/meses/semanas/horas/
  minutos/hace/dentro), `README.md` (Phase 5 v2 section, test list).
- **Changed tests (documented rule changes, not silent edits):**
  `tests/test_phase2.py::test_conversation_memory_keeps_last_six`
  → `keeps_last_eight` (cap is 8 now);
  `tests/test_phase3.py::test_conversation_memory_records_exchanges`
  (second question now differs — exact duplicates are not recorded
  twice); `tests/test_phase5.py::test_system_prompt_has_today_tools_and_name_rule`
  (asserts native tool names instead of the retired `CALL:` text).
- **Unchanged:** everything else, including all of Phase 0–4
  behaviour. No functionality was removed.

## 5. Test results

```
$ python3 -m pytest -q
394 passed, 1 skipped in ~7s
```

(300 from Phases 0–5 v1, all still passing; **89 new** in
`tests/test_phase5_v2.py`; **2 new** in `tests/test_phase5.py` for
the Windows fix below; **3 new** in `tests/test_phase5_v2.py` for
the hermeticity fix in §5.2; 1 skipped is the scikit-learn backend
test — scikit-learn is not installed, the pure-Python classifier
is the default path.)

### 5.1 Windows-only test failures — fixed (Nov 16, 2026)

David ran the suite on Windows (Python 3.14) and got **387 passed,
1 skipped, 2 failed** — the only failures in the whole suite:

1. `test_setup_llm_sh_syntax_ok` — runs `["bash", "-n", <path>]`.
   On Windows bash does not exist and the Windows path got mangled
   (`/bin/bash: C:UsersDavidDownloadssalvino-phase5-v2setup-llm.sh:
   No such file or directory`, returncode 127).
2. `test_setup_llm_sh_without_ollama_fails_gracefully` — runs
   `["sh", <path>]` with a Unix `PATH`. On Windows `sh` does not
   exist: `FileNotFoundError: [WinError 2]`.

Root cause: **test bugs, not Salvino bugs.** `setup-llm.sh` is the
macOS/Linux script; on Windows the correct script is
`setup-llm.bat`. The tests wrongly assumed a Unix shell exists.

Fix (test-only, no Salvino behaviour changed): both `.sh` tests
are now marked
`@pytest.mark.skipif(sys.platform == "win32", reason="setup-llm.sh
is the Unix script; Windows uses setup-llm.bat")`, so they skip
cleanly on Windows and still run on Linux/macOS (verified: they
PASS on Linux, not skipped). Two new content-only tests run on
every platform without executing anything:
`test_setup_llm_bat_exists_and_covers_windows_setup` (the `.bat`
exists, is non-empty, pulls `llama3.2:3b`, sets `OLLAMA_BASE_URL`,
gracefully tells the user to download Ollama from ollama.com when
missing, mentions the Gemini alternative) and
`test_setup_llm_sh_content_covers_unix_setup` (same essentials for
the `.sh`). A grep of the whole `tests/` directory confirmed no
other test shells out to bash/sh or assumes Unix paths.

Expected result on Windows is now **394 passed, 1 skipped**
(the skip is the pre-existing scikit-learn one).

New coverage: schema well-formedness + forbidden tools; strict
validation (13 rejection cases); date arithmetic (leap years,
month-end clamping, all units, negative amounts); the three date
questions from a fixed clock; the native loop (tool → tool message
→ composed answer, unknown-tool recovery, invalid-args feedback
and correction, iteration cap, provider failure/exception);
history + memory reaching the model; history capped at 16
messages; the memory gate (explicit save works, inferred fact
refused); the contextual date chain end to end; conversation cap
8 + dedupe; Ollama + OpenAI `chat_with_tools` transport mocked
(tool_calls parsed, malformed arguments are errors, unreachable
Ollama is an honest failure); timeout/iteration env vars.

Two real bugs were found and fixed *by* the new tests (see §1,
`language.py`): follow-ups in Spanish were answered in English.

Live demo (mocked native LLM — the loop and tool results are
real, the model is a script standing in for Ollama):

```
> ¿Qué día es mañana?
| ◉ Salvino | REPLY |
| Mañana es martes 17 de noviembre de 2026. |

> ¿Qué fecha fue hace 32 años?
| ◉ Salvino | REPLY |
| miércoles 16 de noviembre de 1994. |

> ¿Qué fecha será dentro de 80 días?
| ◉ Salvino | REPLY |
| jueves 4 de febrero de 2027. |

> ¿y dentro de 80 días?
| jueves 4 de febrero de 2027. |

> ¿y hace 32 años?
| miércoles 16 de noviembre de 1994. |
```

Every answer carries "(Reasoned by <provider> — the LLM brain.)".

### 5.2 Non-hermetic tests — fixed (Nov 16, 2026)

David ran the suite on Windows after `setup-llm.bat` and got
**349 passed, 3 skipped, 40 failed in 391 seconds (6.5 min)** —
every failing output carried "(Reasoned by ollama — the LLM
brain.)". Root cause: the tests were **not hermetic**. They read
the real environment, and `setup-llm.bat` had persisted
`OLLAMA_BASE_URL` with `setx`, so every `Agent()` built a
`ReasoningBrain()` that picked up the REAL llama3.2:3b. The model
answered every test in its own words (often in Spanish, with
different phrasing), breaking tests that assert exact
deterministic strings ("Photosynthesis is a system", "help"
hint, "IMG_", "3*x**2", "Understood as empathy_distress",
"confidence", "not alone", "rest", teach/missed, Spanish
greetings expecting "Hola", dates expecting "Hoy es" / "lunes" /
"Son las" / "Today is" / "It's"). The 391 s runtime is the
symptom: every test called the real model. On the build VM there
was no Ollama and no env set, so this never showed.

A second, shared-state leak made it worse: `Agent()` defaults
to the on-disk `data/conversation.json`, `data/missed.json`,
and `data/memory.json`, so exchanges recorded by one test were
loaded as history by the next test's brain. That is why "blorp"
answered about photosynthesis — the brain was fed stale
photosynthesis exchanges left in `data/conversation.json` by
earlier tests. The shipped `data/` files themselves were stale
(8 old exchanges, 50 old misses); they were reset to pristine
empty state as part of this fix (`memory.json` seeds and
`intents.json` training data untouched).

Fix (`tests/conftest.py`, autouse fixture — no test had to
change): every test now runs with all LLM/network env vars
removed (`OLLAMA_BASE_URL`, `LLM_BASE_URL`, `OLLAMA_MODEL`,
`LLM_MODEL`, `GEMINI_API_KEY`, `GEMINI_MODEL`, `OPENAI_API_KEY`,
`LLM_API_KEY`, `LLM_VISION_MODEL`, `SALVINO_*`, `SALVINO_PHONE_URL`,
`MYMEMORY_EMAIL`), `urllib.request.urlopen` replaced with a stub
that raises `URLError` (every caller already handles that
honestly), and the shared `data/` files reset to a clean slate
and restored afterwards. A test that needs an LLM must inject a
fake provider object — never via env.

Step-2 finding — a REAL bug, not just a test artefact: in
David's run, the bare "what is photosynthesis" DETAIL was the
raw JSON `{"name":"get_wikipedia","parameters":{"topic":
"photosynthesis"}}`. The model had emitted the tool call as
plain-text JSON instead of structured `tool_calls`, and
`brain._reason_native` treated it as a direct answer and showed
it verbatim. Fixed in `brain.py`: `_parse_text_tool_call`
recovers a JSON tool call from message content and executes it
through the normal validated path. The model's invented name
("get_wikipedia") is mapped onto the registered tool
("ask_wikipedia") by a recovery-only alias table — structured
`tool_calls` are still validated strictly, and an unknown tool
in JSON text is never executed. 3 regression tests added
(`test_parse_text_tool_call_shapes`,
`test_native_brain_recovers_tool_call_emitted_as_text_json`,
`test_text_tool_call_json_for_unknown_tool_is_not_executed`).

The two `test_no_llm_honest_limits_ask_instead_of_guessing`
params that failed in the opposite direction on David's machine
("cual es la formula de velocidad?" and "que funciones tienes?"
returned live Wikipedia answers) now run in genuine no-LLM,
no-network mode and pass as written — no test change needed.
(The live Wikipedia answer had come through the formula
pipeline's network fallback; with the network stub it honestly
reports unreachable and the fallback clarifies.)

Verification (this VM): full suite **394 passed, 1 skipped in
~7 s** normally, and **394 passed, 1 skipped in 5.5 s** with
`OLLAMA_BASE_URL=http://localhost:11434 OLLAMA_MODEL=llama3.2:3b
GEMINI_API_KEY=fake OPENAI_API_KEY=fake` set — plus a fake
Ollama server on port 11434 answering valid-looking responses
received ZERO requests from the suite (the only logged hit was
the health check). Expected result on David's machine is now
**394 passed, 1 skipped** — the same, with or without Ollama
installed, because the tests never touch it.

### 5.3 Hardcoded weekday rotted — fixed (Nov 28, 2026)

David's Windows run (Nov 28, 2026): **391 passed, 3 skipped, 1
failed in 18.41 s** — the hermetic fix from §5.2 held (fast
again, no Ollama leak; the 3 skips are the 2 Unix `.sh` tests
plus the scikit-learn one). The single failure:

`tests/test_phase5_v2.py::test_contextual_date_chain`, line 761:
`assert "miércoles" in out3` — the actual answer was
"lunes 28 de noviembre de 1994".

Root cause: **a test bug, not a Salvino bug.** The test was
written Nov 16, 2026, when "today minus 32 years" was
Nov 16, 1994 — a Wednesday ("miércoles"). On Nov 28, 2026,
32 years ago is Nov 28, 1994 — a Monday ("lunes"), verified
with `date -d` (1994-11-16 was Wednesday, 1994-11-28 was
Monday). The `date_shift` TOOL computed correctly; the test
hardcoded a weekday that is only true on Nov 16. The rest of
the test already computed its expectations dynamically from
the real clock (tomorrow, in-80) — only the "miércoles"
assertion was hardcoded.

Fix (test-only, no runtime code changed): the expected
-32-years date is now computed with the tool's own helpers —
`format_shifted_date(shift_date(now, "years", -32), "es",
"years", -32)` — and asserted as one full weekday-bearing
Spanish string, covering year, weekday, and language at
once. The same sweep found one more latent rot of the same
kind: `test_native_brain_sends_history_and_memory_to_the_model`
asserted the literal year `"2026"` in a system prompt built
from the real clock — it would have failed on Jan 1, 2027.
It now asserts `str(now_bogota().year)`. Every other weekday
/ date assertion in the suite was checked and uses either the
frozen `FIXED_NOW` clock or a dynamically computed expectation,
so no other fix was needed.

Verification (this VM): full suite **394 passed, 1 skipped in
5.30 s**; the fixed test passes, and the Nov 16 logic was
checked separately — `shift_date(2026-11-16, "years", -32)`
formats as "miércoles 16 de noviembre de 1994", so the test
would have passed on the day it was written. Expected result
on David's machine is now **394 passed, 3 skipped** (the
Windows skips), with no failures.

## 6. What still requires validation with REAL Ollama

Nothing in this phase called a live model. The mocked tests
prove the *loop* (reason → validate → execute → compose), the
*validation*, and the *arithmetic* — not the model's judgement.
On David's Victus, with a real `llama3.2:3b`, these must still
be verified:

1. **The native round-trip**: `/api/chat` with a `tools` array
   returns real `tool_calls` for the three date questions and
   for unseen phrasings (a 3B model sometimes answers in text
   instead of calling a tool, or calls the wrong tool — the
   validation + feedback loop is designed for exactly that, but
   it must be seen working).
2. **The model's own tool choice** for the 8 earlier failing
   inputs and for new ones (greeting with a name typo, Spanish
   empathy, bare "velocity").
3. **Latency on the RTX 3050** — first-token time and full
   answer time for a tool round-trip; whether the 6 GB VRAM
   holds model + context comfortably.
4. **Gemini with a real key** through the OpenAI-compatible
   endpoint (mocked here; Google calls it a beta).
5. **Multi-round tool use** — a question needing two tools in a
   row (e.g. a date shift, then a Wikipedia lookup about that
   date's event) against the 5-iteration cap.

## 7. Exact instructions — run and verify on Windows

On David's HP Victus, in PowerShell, from the project folder
(`C:\Users\David\Downloads\smart-glasses-agent`):

```powershell
# 1. Unzip the new version (salvino-phase5-v2c.zip) over the folder,
#    or copy it fresh. Then install the dev dependencies:
pip install -r requirements-dev.txt

# 2. Install Ollama (once): https://ollama.com/download
#    Then pull the model (once, ~2 GB):
ollama pull llama3.2:3b

# 3. One-command setup (sets OLLAMA_BASE_URL for future sessions):
.\setup-llm.bat

# 4. Check the model is there and the server answers:
ollama list
ollama run llama3.2:3b "hola"
# (Ctrl+D / /bye to leave the chat. If Salvino ever says
# "Ollama unreachable", run `ollama serve` in a second window.)

# 5. Run the tests (proves the loop, validation, and arithmetic):
python -m pytest -q
# Expected: 394 passed, 1 skipped

# 6. Run Salvino and try the verification set:
python agent.py
```

Try, in order — the first three are the ones this phase was
built for, the rest exercise the loop:

```
¿Qué día es mañana?
¿Qué fecha fue hace 32 años?
¿Qué fecha será dentro de 80 días?
¿y dentro de 80 días?
¿y hace 32 años?
hola Slavino
me siento triste
cual es la formula de velocidad?
velocity
que funciones tienes?
recuerda que me gusta el jazz
que sabes de mi?
```

Expected: tomorrow is **martes 17 de noviembre de 2026**; 32 years
ago is **miércoles 16 de noviembre de 1994**; in 80 days is
**jueves 4 de febrero de 2027**; the follow-ups resolve from
context; every answer carries "(Reasoned by ollama — the LLM
brain.)" in its DETAIL. If a question is answered in the wrong
language, or the model answers a date without calling a tool
(the DETAIL shows no tool), or Ollama is unreachable — tell
Vannevar exactly what you typed and what came back, and that is
the next fix.

Alternative (no Ollama): set the Gemini key David already uses
for Casper — `setx GEMINI_API_KEY "your-key"` — close and reopen
PowerShell, then run `python agent.py`. Ollama wins when both
are set, because it is free and local.

## 8. Deliverable

- Zip: `~/workspace/salvino-phase5-v2c.zip` (see parent agent's message)
- Backup of the pre-rebuild project:
  `~/workspace/smart-glasses-agent-backup-phase5/`
- This report: `~/workspace/smart-glasses-agent/REPORT_PHASE5.md`
