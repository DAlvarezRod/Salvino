# Salvino — AR smart glasses agent (software prototype, Phase 11)

Paladin-style AR smart glasses, like Paladin's EDITH glasses in
Marvel *VisionQuest* + Ray-Ban Meta: normal-looking black
rectangular frames, a waveguide MicroLED display in the lens, an
own AI agent, a 12MP camera, mic array and open-ear speakers.

**Phase 1.5 is still software only. No hardware exists yet.** It
simulates in a terminal what the glasses will do — but now
Salvino *thinks better*: bare questions route to ask, `bye` /
`close` exit, real maths with SymPy, a persona with memory, real
bibliography, and spelling tolerance. Nothing is faked: when a
service has no answer, is unreachable, or its quota is gone,
Salvino says so.

Agent name: **Salvino** — after Salvino D'Armate, Florence c.1286,
credited inventor of eyeglasses. A historical (not mythical), niche
name, chosen Nov 15, 2026. It lives in `config.py` as `AGENT_NAME` —
change that one string to rename everywhere.

## How to run

```bash
cd ~/workspace/smart-glasses-agent
python3 agent.py
```

Requires Python 3.10+. Core uses **stdlib only** — the live
services (Wikipedia, MyMemory) are plain HTTPS via `urllib`.

```bash
python3 -m pytest -v   # tests (needs pytest, see below)
```

Install dev deps once, if needed:

```bash
pip install --break-system-packages pytest Pillow
```

Optional maths + spelling deps (Phase 1.5, recommended):

```bash
pip install --break-system-packages sympy pyspellchecker
```

Without SymPy only plain arithmetic works — symbolic
solve/derivative/integral honestly say "install sympy".
Without pyspellchecker the built-in difflib/Levenshtein
corrector in `spell.py` is used instead.

```bash
pip install --break-system-packages openai-whisper
# or: pip install --break-system-packages SpeechRecognition PyAudio
```

Optional LLM key (no key = Wikipedia answers, see below):

```bash
export OPENAI_API_KEY="..."   # never put a key in a file or commit one
export LLM_MODEL="gpt-4o-mini"  # optional, this is the default
```

## Architecture (text diagram)

```
typed input / mic (listen)
        |
        v
dispatcher.py  -- strip wake word ("hey Salvino, ...")
              -- exact match -> prefix/args -> fuzzy -> unknown
        |
        v
agent.py (Agent) -- owns state: battery, last scene, camera
        |   \        \
        |    \        \-- camera.py : photo / record state machine
        |    \             writes data/captures.json (metadata only)
        |     \
        |      \-- vision.py : REAL basic image analysis
        |           (format, size, colours; no VLM yet)
        |      \-- llm.py : Wikipedia (default) / env LLM hook
        |      \-- translate.py : MyMemory free API
        |      \-- voice.py : Whisper / SpeechRecognition / none
        |
        v
hud.py  -- glanceable card: max 3 lines, max 40 chars/line
           + DETAIL block below the card for long answers
        |
        v
terminal (the "lens")
```

| File | What it does | Concept it teaches |
|---|---|---|
| `config.py` | `AGENT_NAME`, wake word, HUD size, simulated battery | One place for all tunables |
| `agent.py` | REPL loop + `Agent.handle()` command handlers | State machine; split compute |
| `dispatcher.py` | Wake-word strip, exact → prefix → fuzzy → unknown | How voice assistants parse |
| `hud.py` | `render_card()` / `wrap_to_hud_lines()` / `truncate_line()` + `render_response_with_detail()` | Glanceable UI: brief by design; DETAIL below the card |
| `vision.py` | `describe_scene()` — real file analysis, `detected` only on real measurement | Camera ≠ vision; VLM is a later plug-in |
| `camera.py` | `Camera` class: photo, start/stop/toggle record, JSON log | Capture as a state machine |
| `llm.py` | `WikipediaProvider` (real, no key) + `EnvLLMProvider` hook (env key only); now returns real `sources` (primary + related links from the API) and retries once on a spell-corrected question | Pluggable providers; honest "not found"; bibliography is real URLs only |
| `translate.py` | `translate_text()` via MyMemory free API | Explicit source lang; quota errors reported, never faked |
| `voice.py` | `listen_once()` — Whisper → SpeechRecognition → install message | Graceful degradation; mic layer is mockable |
| `math_solver.py` | **NEW (1.5)** — SymPy solver: equations, systems, derivatives, integrals, limits, matrices; safe AST fallback without SymPy | Real computer algebra; steps in DETAIL; never invents a number |
| `persona.py` | **NEW (1.5)** — persona: warm, direct, honest AI; empathy, opinions (verdict + reasons + tradeoff, labelled as a view) | Simulated empathy only — never claims to truly feel |
| `memory.py` | **NEW (1.5)** — `PersonalMemory`, plain JSON at `data/memory.json`; seeded only with what David gave | Your memory, readable/editable/deletable by you |
| `spell.py` | **NEW (1.5)** — difflib/Levenshtein corrector (+ optional pyspellchecker); command + question correction, always labelled | A guess is shown, never hidden |
| `tests/` | 126 pytest tests | Every rule above is tested |

## Commands

Type a bare command, or prefix it with the wake word, e.g.
`hey Salvino, take a photo`. `listen` uses the mic when a voice
engine is installed; otherwise it says so and you type instead.

```
help                          show commands (fits one HUD card)
look <description or path>    real file analysis for an image path;
                              user-described text is labelled as such
photo                         take a photo (saves metadata record)
record                        start / stop video recording (toggle)
ask <question>                real answer: Wikipedia, or env LLM if set
what is <thing>               bare questions also route to ask
solve <equation>              e.g. solve x^2 - 4 = 0; systems with "and"
calc <expr>                   e.g. calc 2+2 * 3
derivative of <expr>          e.g. derivative of x^3
integral of <expr> [from a to b]   e.g. integral of x^2 from 0 to 3
remember <fact>               remember that I like jazz / who am I?
memory                        profile + recent episodes (Phase 9)
forget <text>                 preview matches, then forget confirm
save today                    save this session as an episode now
translate <text> to <lang>    real translation (MyMemory);
                              also: translate <text> from <src> to <lang>
listen                        listen once on the mic, run what you said
time                          current time
battery                       simulated battery %
what do you see               repeat the last look result
clear                         clear the screen
exit / quit / bye / close     end the session
```

Misspellings work too: `photot`, `lok a red bike`, `what is
fotosynthesis` — Salvino corrects them and says so
("(Understood 'photo'.)" / "(Spelling: fotosynthesis ->
photosynthesis.)"). Follow-ups work off conversation memory:
after `derivative of x^3`, try `and what about its derivative?`.

## HUD discipline — card vs DETAIL

Long answers stay OUT of the 3×40 card. The card shows a short
summary; the full answer prints below it as a DETAIL block with
its source. Example: `ask` shows one sentence on the card, the
full Wikipedia extract + link below it.

## Demo transcript (live, Nov 15, 2026)

```
> ask what is photosynthesis
+------------------------------------------+
| ◉ Salvino | ASK                          |
+------------------------------------------+
| Photosynthesis is a system of biological |
| processes by which photopigment-bearing  |
| autotrophic organisms, such as most...   |
+------------------------------------------+

DETAIL:
Photosynthesis is a system of biological processes by which photopigment-
bearing autotrophic organisms, such as most plants, algae and cyanobacteria,
convert light energy—typically from sunlight—into the chemical energy
necessary to fuel their metabolism. [...]
Source: https://en.wikipedia.org/wiki/Photosynthesis

> translate hello to Spanish
+------------------------------------------+
| ◉ Salvino | TRANSLATE                    |
+------------------------------------------+
| Translation failed.                      |
+------------------------------------------+

DETAIL:
Translation service error: HTTP 429.
```

That failure is real and honest, not a bug in Salvino: MyMemory's
anonymous free quota for this shared IP was already exhausted
that day ("YOU USED ALL AVAILABLE FREE TRANSLATIONS FOR TODAY —
NEXT AVAILABLE IN 09 HOURS 55 MINUTES"). The code detects the
quota warning and reports it instead of showing the warning text
as a translation. The success path is proven by the mocked tests
in `tests/test_translate.py` (a mocked MyMemory reply of "Hola").
Fix on a real machine: set `MYMEMORY_EMAIL` (raises the quota)
or wait for the quota reset.

```
> look demo-bike.png
+------------------------------------------+
| ◉ Salvino | LOOK                         |
+------------------------------------------+
| PNG 200x120, 404 bytes. colours: #dc2828 |
| 90%, #ffffff 7%, #f3b7b7 1%. Basic image |
| analysis — not a VLM yet.                |
+------------------------------------------+

DETAIL:
PNG 200x120, 404 bytes. colours: #dc2828 90%, #ffffff 7%, #f3b7b7 1%. Basic
image analysis — not a VLM yet. (Real image analysis — basic facts only, no
VLM yet.)
```

`demo-bike.png` (a red/white test image) is in the repo root; try
`look demo-bike.png` yourself. `ask` and `translate` in the old
Phase 0 demo are replaced by the live behaviour above.

`photo` also appends a record to `data/captures.json`, e.g.:

```json
[{"timestamp": "2026-11-15T22:54:06", "mode": "photo",
  "filename": "IMG_20261115_225406_001.jpg", "recording": false}]
```

## Phase 1.5 demo transcript (live, Nov 15, 2026)

```
> what is photosynthesis        <- bare question, no "ask" needed
| ◉ Salvino | ASK |
| Photosynthesis is a system of biological |
| processes by which photopigment-bearing  |
| autotrophic organisms, such as most...   |

DETAIL:
Answer: Photosynthesis is a system of biological processes [...]
Why: The term photosynthesis usually refers to oxygenic
photosynthesis, a process that releases oxygen [...]
Sources:
1. Photosynthesis — https://en.wikipedia.org/wiki/Photosynthesis
2. 3-phosphoglycerate — https://en.wikipedia.org/wiki/3-phosphoglycerate
3. 3-phosphoglyceric acid — https://en.wikipedia.org/wiki/3-phosphoglyceric_acid
4. ABC model of flower development — https://en.wikipedia.org/wiki/ABC_model_of_flower_development
5. ATP synthase — https://en.wikipedia.org/wiki/ATP_synthase

> what is fotosynthesis         <- misspelled: corrected + labelled
(same answer, plus "(Spelling: fotosynthesis -> photosynthesis.)")

> solve x^3 - 6*x^2 + 11*x - 6 = 0
| ◉ Salvino | MATH |
| x = 1, x = 2, x = 3          |

DETAIL:
Equation: x**3 - 6*x**2 + 11*x - 6 = 0
Rearranged: x**3 - 6*x**2 + 11*x - 6 = 0
Factored: (x - 3)*(x - 2)*(x - 1) = 0
Solutions: x = 1, x = 2, x = 3

> derivative of x^4   ->  4*x**3
> integral of 2*x from 0 to 5   ->  25

> who am I?
| ◉ Salvino | MEMORY |
| I remember you, David.       |

DETAIL:
Here's what you've told me:
- Your name is David.
- You study Systems Engineering.
- You are building these AR smart glasses (Salvino).

> what do you think about learning French
| ◉ Salvino | OPINION |
| My view: learning french is worth it —   |
| with a catch.                            |

DETAIL:
My view (Salvino's opinion, not a fact): learning french is worth doing.
Why: it compounds [...]
Tradeoff: it costs time and focus [...] cap it — a small, real
version first, then decide if it's worth more.
```

## What Phase 1 made real vs what is still a stub/hook

| Feature | Phase 1 | Still a stub / hook |
|---|---|---|
| Voice input | `listen`: real mic via Whisper or SpeechRecognition when installed; clear install message + typed fallback when not | On-device wake-word detection (typed wake word still simulated) |
| HUD display | Terminal box, 3 lines × 40 chars + DETAIL block below the card | Waveguide MicroLED lens, monocular right-eye, lower corner |
| Camera | Metadata record only, no image bytes | Real 12MP camera, 3K video, LED recording indicator |
| Vision (`look`) | REAL basic analysis of image files: format, dimensions, file size, dominant colours; `detected=True` only on real measurement | VLM: no objects / text recognised yet — `objects` stays `[]`, `text_seen` stays `""` |
| `ask` (LLM brain) | REAL: Wikipedia by default; OpenAI-compatible LLM live when `OPENAI_API_KEY`/`LLM_API_KEY` is set, with conversation memory (last 6 exchanges) | No on-device small model yet; no key set by default |
| `translate` | REAL: offline 50-phrase EN↔ES phrasebook first, argos-translate if installed, MyMemory fallback; known-bad `testvalue` output rejected | MyMemory quota still applies for non-phrasebook words |
| Battery | Simulated 87%, −1% per capture | Real battery + charging case |
| Speakers / mic | Not present | Open-ear speakers, 5–6 mic beamforming array |

**Deliberate honesty rule:** no provider ever invents a vision
result, an answer, or a translation. A fake confident answer on
your face is worse than "not connected yet" — every failure
(quota, no page, no mic, no network) is shown as a failure.

## Phase 1 — done (Nov 15, 2026)

1. **Agent name — done:** Salvino, after Salvino D'Armate (see `config.py`).
2. **Real voice in — done:** `listen` + Whisper/SpeechRecognition,
   on-device wake-word detection still to come.
3. **Real LLM brain — done:** Wikipedia by default, env-LLM hook.
4. **Real vision — done (basic):** real file analysis in
   `vision.describe_scene()`; VLM still Phase 2.
5. **Real translation — done:** MyMemory engine in
   `translate.py`.
6. **Phone split-compute — in progress:** the module boundaries
   (`hud.py` / `vision.py` / `llm.py` / `translate.py` /
   `voice.py` / `camera.py`) are where the split will happen —
   `agent.py` should not need to change.

## Phase 1.5 — done (Nov 15, 2026)

1. **UX fixes — done:** bare questions route to ask; `bye` /
   `goodbye` / `close` / `quit` / `salir` / `adios` all exit.
2. **Real maths — done:** SymPy solver (`math_solver.py`) —
   equations (incl. cubic), systems, derivatives, integrals
   (definite + indefinite), limits, matrices; steps in DETAIL.
3. **Persona + memory — done:** `persona.py` (warm, direct,
   honest AI; empathy + labelled opinions) and `memory.py`
   (`data/memory.json`, seeded only with David's own facts).
4. **Real bibliography — done:** `ask` DETAIL now shows Answer /
   Why / Sources — primary Wikipedia page + related links from
   the API, all real URLs, never invented.
5. **Misspelling tolerance — done:** `spell.py` (difflib +
   Levenshtein, optional pyspellchecker); commands and questions
   are corrected and the correction is always shown.

## Honest limits (Phase 2)

- Salvino has **no real feelings** — empathy is simulated and
  labelled as such; he never claims to be human.
- **VLM needs a key** — `look` reports real image facts by
  default; objects / text are filled only when an
  OpenAI-compatible key is set (mocked in tests).
- **LLM needs a key** — factual answers are Wikipedia unless
  David sets `OPENAI_API_KEY` / `LLM_API_KEY`; opinions are
  rule-based reasoning unless the LLM is configured.
- **Translate is offline-first now** — common phrases come
  from the local phrasebook; MyMemory is the fallback, and its
  known-bad `testvalue` output is rejected, never shown.

## Phase 2 — done (Nov 15, 2026)

David tested Phase 1.5 on Windows and found 3 bugs — all fixed
first, as the acceptance tests for this phase:

1. **`what is fotosyntsis?` / `fotosintesis?` → photosynthesis.**
   Before: "I don't know that yet." Root causes: the spell
   corrector only allowed edit distance ≤ 2 (both words are
   distance 4 from "photosynthesis"), and "fotosintesis" is
   correct Spanish, not a typo. Fix: long words (≥ 9 letters)
   now allow distance ≤ 4 at ratio ≥ 0.75; a Spanish→English
   cognate map (`spell.py`); Wikipedia OpenSearch suggestions
   as a second correction source; Spanish Wikipedia as a final
   fallback. Live check: English OpenSearch returns [] for
   both words, Spanish OpenSearch returns "Fotosíntesis".
   The correction is shown in DETAIL: "(Spelling: fotosyntsis
   -> photosynthesis.)"
2. **`I'm lonely` → empathy.** Before: Unknown ("Did you mean
   'time'?"). Fix: empathy triggers expanded in `persona.py`
   to lonely, alone, sad, depressed, anxious, worried, scared,
   afraid, overwhelmed, stressed, bored, angry, upset, homesick,
   heartbroken — each with a distinct, warm, non-clinical reply
   + one concrete next step, no medical advice, no claiming to
   truly feel. "I'm lonely" answers: "You're not alone right
   now. I'm here." + an offer to talk / a song / a walk / a
   message to someone missed.
3. **`what is the formula for velocity?` → `v = d / t`.**
   Before: "No Wikipedia page found for 'the formula for
   velocity'." Fix: new `formulas.py` — a curated DB of
   standard formulas (velocity, acceleration, force, kinetic /
   potential energy, momentum, Ohm's law, power, work, density,
   pressure, frequency, wavelength, quadratic formula,
   Pythagoras, circle/sphere, gravitation, E = mc²), each with
   variables explained and a real source URL. "formula for X"
   is parsed first; if X is not in the DB, Wikipedia is searched
   for X alone, not the whole phrase. HUD shows the formula
   only; DETAIL shows variables + source.

Then the Phase 2 core:
4. **Real LLM brain — wired live** (`llm.py`): `EnvLLMProvider`
   now POSTs to an OpenAI-compatible `/chat/completions`
   endpoint (stdlib urllib, key only from `OPENAI_API_KEY` /
   `LLM_API_KEY`, model from `LLM_MODEL`, default
   `gpt-4o-mini`, base URL from `LLM_BASE_URL`). When a key is
   set, `ask` and opinion questions use the LLM first, with
   Wikipedia as fallback; when no key is set, Wikipedia
   behaviour is exactly as before. Conversation memory
   (`conversation.py`, `data/conversation.json`, last 6
   exchanges) is passed to the LLM as context, so follow-ups work.
5. **Offline translation** (`translate.py`): order is now
   (1) local 50-phrase EN↔ES phrasebook + argos-translate if
   installed, (2) MyMemory. MyMemory's known-bad outputs
   (`testvalue`, etc.) are blocklisted and rejected — Salvino
   says honestly it can't trust that translation instead of
   showing it. `translate hello to Spanish` now returns "hola"
   from the phrasebook, offline.
6. **Real VLM hook** (`vision.py`): `VLMProvider` sends the
   image (base64) to an OpenAI-compatible vision endpoint when
   a key is set, and fills `objects` / `text_seen` from the
   real reply; with no key, `look` keeps Phase 1 basic facts
   and says so. Tests mock the HTTP layer.
7. **Phone split-compute** (`phone_client.py`, new stub):
   `PhoneClient.ask_remote()` / `translate_remote()` call the
   local providers in Phase 2, with a documented TODO + interface
   for a phone server in Phase 3 (`SALVINO_PHONE_URL`).

## Phase 3 — done (Nov 15, 2026) — the reasoning brain

David's test first: "I'm feeling bad", "I feel awful" and
"today was terrible" ALL returned Unknown. The Phase 1.5/2
empathy was a keyword list — it could never generalise, and
adding words one by one is patching, not thinking. So Phase 3
replaces the list with a brain that reasons. 189 tests passing.

**Why keyword lists fail:** a list only answers sentences
someone wrote down. A person can say they feel bad in a
hundred ways; the list grows forever and still misses the next
one. A trained classifier generalises from examples instead.

**How the reasoning engine works — Understand -> Think -> Respond -> Learn:**

1. **Understand** (`reasoning.py`, `data/intents.json`): a
   TF-IDF intent classifier, pure Python stdlib, trained on
   24 intents x 10-27 example phrasings. Features are word
   unigrams + bigrams, plus two generalising features from
   `empathy.py`: a feeling-family token (`FEEL_distress`,
   `FEEL_loneliness`, ...) shared by every word in that family,
   and a sentiment token (`SENT_NEG` / `SENT_POS`). An unseen
   sentence like "today was terrible" shares those features
   with the training examples even though its exact words
   differ. Score per intent = 0.6 x closest example + 0.4 x
   top-3 mean (a near-duplicate is strong evidence; the mean
   stops one lucky word dominating). If scikit-learn is
   installed, a LogisticRegression on the same features is used
   instead — same interface, same answers. Negative sentiment
   boosts empathy intents by +0.20 (negative feeling *is*
   evidence for distress; it never drags a factual question
   into empathy). Below confidence 0.5 Salvino asks a
   clarifying question instead of guessing wrong.
2. **Think** (`empathy.py`, `llm.py`): sentiment is scored by
   a lexicon with intensifiers ("really awful" < "awful") and
   negation ("not good", "not doing great" flip polarity).
   Empathy is *composed*, not templated: Acknowledge (the
   user's own feeling words) + Validate (why it makes sense,
   by feeling family) + one concrete next step + an offer.
   The LLM is the reasoner when one is configured: it gets
   persona + intent + conversation history + tool results
   (Wikipedia / maths / formulas) and reasons over them.
3. **Respond:** the HUD still shows only the short answer
   (3x40); DETAIL now also shows the reasoning trace —
   "Understood as empathy_distress (confidence 0.69) because
   words: bad, feel matched. Sentiment: negative." — so David
   can see *why* Salvino understood it that way.
4. **Learn** (`learning.py`): every Unknown / low-confidence
   input is logged to `data/missed.json`. `missed` shows the
   last 5; `teach <what you said> -> <intent>` adds a real
   example to `data/intents.json` and retrains in-session.
   That is training, not hardcoding.

**Free ChatGPT-like reasoning (Ollama, no key, no money):**
Phase 5 made this one command — run `setup-llm.bat` (Windows)
or `setup-llm.sh` (macOS/Linux): it checks for Ollama, pulls
`llama3.2:3b` (~2 GB, once), and sets `OLLAMA_BASE_URL`. Manual
steps, if you prefer them: install Ollama from ollama.com, run
`ollama pull llama3.2:3b`, set
`OLLAMA_BASE_URL=http://localhost:11434` (and optionally
`LLM_MODEL=llama3.2:3b`) before running `python agent.py`.
Ollama runs the model on David's own machine — no account, no
key, no per-message cost. With a Gemini key instead (the one
Casper already uses), set `GEMINI_API_KEY` — model
`gemini-2.5-flash` by default. With an OpenAI key, set
`OPENAI_API_KEY` (or `LLM_API_KEY`) and `LLM_MODEL` (default
`gpt-4o-mini`). Priority: Ollama first, then Gemini, then
OpenAI. With nothing configured, the trained classifier +
Wikipedia is the fallback brain, and Salvino says so honestly
— it never pretends the local brain is a full LLM.

**Honest limits:** the local brain is not a full LLM — it
classifies intents and composes replies from detected feelings;
it cannot do open-ended reasoning, understand a typo in the
agent's own name, or turn a Spanish question into the right
tool. That is exactly what the LLM is for. Empathy is simulated
and labelled. The VLM and LLM need a key (Gemini/OpenAI) or a
local model (Ollama) to be truly like Claude/ChatGPT — mocked
in tests, not called live here.

**Also fixed in Phase 3:** the spell corrector "corrected"
"lonely" to "only" (edit distance 2), which is what broke "I'm
lonely" in the classifier path — feeling words are now never
auto-corrected (`spell.py`).

## Phase 4 — done (Nov 16, 2026) — bilingual greetings, Spanish date/time, safe exit

David tested Phase 3 locally and found three bugs — all reproduced
on the current code before fixing:

1. **`hola Salvino` → HELP.** `hola` is Spanish hello; there was no
   Spanish greeting in the training data, and the spell corrector
   "corrected" `hola` to `help`.
2. **`hi Salvino` → HMM "Did you mean 'greeting'?"** It classified
   as greeting at 0.853 confidence — but there was NO greeting
   handler, so it fell through to clarify and got logged as a miss.
3. **`que dia es hoy?` → GOODBYE.** The fuzzy exit matcher read
   `que` as `quit` (edit distance 2) and shut Salvino down. A
   question must never exit the glasses.

Fixes:

- **Real greeting handler** (`persona.greet()`): `hi` / `hey` /
  `hello` / `hola` / `buenos dias` / `buenas tardes` / `que tal` —
  with the agent's name stripped, so "hi Salvino" greets. Replies
  in the language used: "Hey David — Salvino here. What do you
  need?" / "Hola David — ¿qué necesitas?". Typing just the wake
  word ("hey Salvino") greets instead of showing help. Greetings
  are never logged as misses.
- **Spanish date/time** (new `date_time` intent + `time` intent
  extended): `que dia es hoy?` → "Hoy es lunes 16 de noviembre de
  2026" (real date, America/Bogota, Spanish weekday/month names),
  `que hora es?` → "Son las 09:09", English equivalents for
  "what day is it today?" / "what time is it?". Date/time routes
  BEFORE any fuzzy matching, so a question can never be exit.
- **Exit is exact-only** (`language.is_exit_text()`): bye, goodbye,
  quit, exit, close, salir, adios/adiós, chau, hasta luego — whole
  tokens, punctuation and the agent's name ignored. No fuzzy
  matching for exit anywhere: the dispatcher only suggests for
  single-word inputs and never suggests exit/quit, and
  `correct_command` never corrects to exit/quit. `que`, `dia`,
  `hoy`, `hola`, `help` can never exit (regression-tested).
- **Bilingual groundwork** (`language.py`, stdlib only): language
  detection from Spanish marker words, a Spanish keep-word list
  the spell corrector must never touch (`hola`, `que`, `dia`,
  `hoy`, `fecha`, `hora`...). Only greeting / date-time / clarify
  replies are bilingual in this phase — the whole agent is NOT
  translated yet.
- **Exit training data trimmed** (`data/intents.json`): "I'm
  leaving" / "that's all for now" / "good night" / "shut down"
  removed — they are not exit words, and keeping them trained the
  classifier to shut Salvino down for inputs that must not exit.
  Greeting gained Spanish examples; `date_time` is a new intent
  (16 examples, EN + ES).

Live demo (Nov 16, 2026, no key, no Ollama):

```
> hola Salvino
| ◉ Salvino | GREETING |
| Hola, David — ¿qué necesitas? |

> hi Salvino
| ◉ Salvino | GREETING |
| Hey, David — Salvino here. What do you need? |

> que dia es hoy?
| ◉ Salvino | DATE |
| Hoy es lunes 16 de noviembre de 2026 |

> que hora es?
| ◉ Salvino | TIME |
| Son las 09:09 |

> que
| ◉ Salvino | HMM |
| I'm not sure I got that. Did you mean 'date_time'?   (no exit)
```

## Phase 5 — done (Nov 16, 2026) — LLM-first reasoning: think by itself, like a human

David's words, after testing Phase 4: *"don't add each question
alone, make it think by itself. Like a human."* He was right, and
he was rejecting the whole approach of Phases 3–4: every new
phrasing got a new training example or a new pre-route — one patch
per question, forever. A human does not match sentences to a list;
a human understands the meaning and then decides what to do. The
only thing in this prototype that can do that is a large language
model. So Phase 5 flips the architecture instead of adding 8 more
patches for the 8 new misses.

**The 8 misses (all reproduced before fixing):**

1. `hola Slavino` → HMM, though the name is one letter off.
2. `que dia es mañana?` → DATE, but today's date, not tomorrow's.
3. `que funciones tienes?` → "No Wikipedia page found for 'que function tienes'."
4. `cual es la formula de velocidad?` → "No Wikipedia page found for 'cual es la formula de velocity'."
5. `formula velocdad` → HMM (ask_formula 0.362).
6. `me siento triste` → HMM (listen 0.348).
7. `formula of velocity` → HMM (ask_formula 0.392).
8. `velocity` → HMM (ask_formula 0.318).

**The flip (new `brain.py`):**

- **LLM first.** When an LLM is configured, the raw input goes
  STRAIGHT to it — persona + tool list + conversation history +
  today's real date. No intent classifier, no confidence
  threshold, no pre-route deciding for it. The classifier never
  runs. Explicit commands you type deliberately (`photo`, `ask
  ...`, `translate ...`, `bye`) still run directly — they are
  your choice of tool, not a question to reason about.
- **Tools, not guesses.** When the LLM needs a fact, a formula,
  a date, or a calculation, it replies `CALL: <tool> <args>` and
  the tool runs locally with real data: Wikipedia, the curated
  formula DB, `datetime` in America/Bogota, SymPy. The result
  goes back to the LLM, which composes the final answer. A date
  is computed, never invented — "mañana" is today + 1 day because
  the LLM chose the `date tomorrow` tool. A typo like "velocdad"
  or "Slavino" is understood by reasoning, not by a correction
  table.
- **Classifier as fallback only.** With no LLM configured, the
  Phase 3 TF-IDF classifier answers what it honestly can and
  asks a clarifying question for the rest. It is labelled as the
  local brain. Nobody grows it as the main strategy any more — no
  new training examples were added for the 8 phrases in this
  phase, and no new special-case pre-routes either.

**Making the LLM usable (the step that matters):**

- **One-command setup:** `setup-llm.bat` (Windows) /
  `setup-llm.sh` (macOS/Linux) — checks for Ollama, pulls
  `llama3.2:3b` (~2 GB, once), sets `OLLAMA_BASE_URL`, prints
  the exact next step. Free, local, no key, no account. This is
  the step that makes Salvino think by itself on David's machine.
- **Gemini (new `llm.GeminiProvider`):** the same key David
  already uses for Casper (`GEMINI_API_KEY`, model
  `gemini-2.5-flash`) works through Google's OpenAI-compatible
  endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`,
  same request/response shape as OpenAI — verified against
  Google's docs, tested mocked). Priority: Ollama first (free),
  then Gemini, then any OpenAI-compatible key. With nothing
  configured, Salvino says so and uses the local fallback.
- **Two structural fixes that are NOT question-by-question**
  (kept, because they are computations, not patches):
  relative dates (`language.date_shift` / `format_relative_date`:
  mañana = today + 1, ayer = today − 1, pasado mañana = +2 — the
  LLM's date tool and the no-LLM date pipeline both compute from
  `datetime`), and exact-only exit (Phase 4, unchanged).
- **Bilingual sentiment lexicon** (`empathy.py`): Spanish feeling
  words (triste, solo, cansado, mal, estresado…) with the same
  weights as their English twins, Spanish composed replies, and
  Spanish language detection for feelings — so "me siento triste"
  gets Spanish empathy even in the fallback, by generalisation
  (shared feeling-family + sentiment features), not by a new
  example. Also fixed in passing: "That sounds triste." (an
  English intensifier in a Spanish sentence) is now "Eso suena
  muy triste."

**Honest limits — what the fallback can and cannot do (no LLM):**

| Input | No LLM | With LLM |
|---|---|---|
| `que dia es mañana?` | ✅ tomorrow's real date | ✅ |
| `me siento triste` | ✅ Spanish empathy | ✅ |
| `hola Slavino` | ❌ clarifies (name typo needs reasoning) | ✅ greets |
| `que funciones tienes?` | ❌ "No Wikipedia page found" | ✅ capabilities list |
| `cual es la formula de velocidad?` | ❌ Wikipedia fail | ✅ `v = d / t` |
| `formula velocdad` / `formula of velocity` / `velocity` | ❌ clarifies | ✅ formula |

The local brain classifies intents and composes from detected
feelings — it cannot do open-ended reasoning, understand typos
in names, or translate a Spanish question into the right tool.
That is exactly what the LLM is for. Run `setup-llm.bat` (or set
`GEMINI_API_KEY`) and all 8 work.

Live demo (Nov 16, 2026, mocked LLM — the loop is real, the model
is a script standing in for Ollama/Gemini; no live LLM call was
made here):

```
> hola Slavino
| ◉ Salvino | GREETING |
| Hola, David — ¿qué necesitas? Estoy aquí para ayudarte. |

> que dia es mañana?
| ◉ Salvino | DATE |
| Mañana es martes 17 de noviembre de 2026 |

> que funciones tienes?
| ◉ Salvino | CAPABILITIES |
| Puedo preguntar, calcular y recordar. |

> cual es la formula de velocidad?
| ◉ Salvino | FORMULA |
| v = d / t |

> formula velocdad
| ◉ Salvino | FORMULA |
| v = d / t |

> me siento triste
| ◉ Salvino | EMPATHY |
| Lo siento mucho, David. |

> formula of velocity
| ◉ Salvino | FORMULA |
| v = d / t |

> velocity
| ◉ Salvino | FORMULA |
| v = d / t |
```

Every answer carries "(Reasoned by <provider> — the LLM brain.)"
in its DETAIL, so David always sees which brain answered.

## Phase 5 v2 — done (Nov 16, 2026) — native function calling: the rigorous rebuild

Phase 5 (v1) made the LLM the primary brain, but it spoke to the
model in a text protocol of its own invention — `CALL: <tool>
<args>` on one line, parsed with a regex. The model had to guess
the format, the arguments were an untyped string, and nothing
stopped a hallucinated tool name from reaching Python. David's
spec for this rebuild is precise: **native Ollama function
calling**, with JSON Schemas, strict validation, and a real
tool loop. The v1 `brain.py` was replaced, not patched.

**What changed, file by file:**

- **New `tools.py` — the tool registry.** 9 tools, each declared
  as a JSON Schema in the exact shape Ollama's `/api/chat`
  `tools` array and OpenAI's function calling use
  (`get_datetime`, `date_shift`, `calculate_math`,
  `ask_wikipedia`, `get_formula`, `translate`,
  `get_capabilities`, `get_memory`, `save_memory`). Python
  validates every call against its schema *before* executing:
  unknown tool, wrong type (a string where an integer belongs —
  and `bool` is not an integer), missing required field, enum /
  range violation, unknown property, malformed base date — all
  rejected, never executed. Date arithmetic is stdlib only
  (`datetime` + `calendar`): months and years shift with
  month-end clamping, so 2024-02-29 + 1 year is 2025-02-28,
  never a crash, and Jan 31 + 1 month is Feb 28 (Feb 29 in a
  leap year). `exit`, `take_photo`, `record`, `delete_memory`,
  and any shell command are NOT tools — the model can never
  call them.
- **Rebuilt `brain.py` — the native loop.** System instructions
  + user message + the last 8 conversation exchanges + the
  relevant personal memory go to the model. It answers directly
  or returns structured `tool_calls`; each call is validated and
  executed by `tools.ToolExecutor`, and the result comes back as
  a `tool` role message for the model to compose the final
  answer from. Configurable cap `SALVINO_MAX_TOOL_ITERATIONS`
  (default 5) and timeout `SALVINO_LLM_TIMEOUT` (default 60s).
  Ollama down / timeout / malformed tool call / invalid
  arguments → honest failure, and the agent falls back to the
  deterministic components. The legacy `CALL:` protocol is kept
  only for `chat()`-only providers (the old test fakes) — native
  providers never touch it. Emotions (positive, negative,
  ambiguous) are interpreted by the LLM when one is configured;
  `empathy.py` is only the no-LLM fallback, labelled as
  simulated empathy.
- **`llm.py` — native transport.** `OllamaProvider` and
  `EnvLLMProvider` (Gemini inherits it) gained
  `chat_with_tools(messages, tools)`: Ollama's `/api/chat` with
  a `tools` array, OpenAI's `/chat/completions` with a `tools`
  array. Tool arguments arriving as a JSON string are parsed;
  a malformed one is an error, not a guess.
- **`agent.py` — the executor wiring.** `_brain_executor()`
  builds the `ToolExecutor` with the real tools (Wikipedia,
  SymPy, formula DB, translate, capabilities, memory).
  `save_memory` is gated on `_explicit_memory_request()` —
  "recuerda que…" / "remember that…" in the user's own words.
  Anything else (including a fact the LLM merely inferred) is
  refused by the program, not by the prompt: the model is told
  to ask first. Explicit commands (`photo`, `exit`, `ask …`)
  still run directly, under program control.
- **`conversation.py` — context strategy, stated exactly.**
  The last **8** exchanges are kept (was 6), older ones are
  dropped; only the question + Salvino's short answer are kept;
  an exact duplicate of the previous exchange is not recorded
  twice. Personal facts live in `memory.py`, never here:
  temporal context and durable knowledge are separate, and the
  brain receives both separately.
- **`language.py` — two real bugs the new tests caught.**
  "días" (plural) and "años" were not Spanish markers, so
  "¿y dentro de 80 días?" and "¿y hace 32 años?" were detected
  as English and answered in English. "dias", "anos", "meses",
  "semanas", "horas", "minutos", "hace", and "dentro" are now
  markers and keep-words.

**Hardware fit (David's machine: HP Victus, Ryzen 5 8645HS,
16 GB DDR5, RTX 3050 6 GB VRAM):** the default model is
`llama3.2:3b` (~2 GB) — it fits comfortably in 6 GB VRAM with
room for the context window. A 7–8B model (~4–5 GB quantised)
would also load but leaves little headroom and spills to CPU on
long contexts; 13B+ will not fit and runs on CPU, far too slow
for glasses. Model selection is env-only: `OLLAMA_MODEL` /
`LLM_MODEL` (default `llama3.2:3b`), `OLLAMA_BASE_URL`
(default `http://localhost:11434`). No paid services anywhere.

**The three date questions (verified with `date -d`, never
hardcoded — the tool computes them):**

| Question | Answer |
|---|---|
| `¿Qué día es mañana?` | Mañana es martes 17 de noviembre de 2026 |
| `¿Qué fecha fue hace 32 años?` | miércoles 16 de noviembre de 1994 |
| `¿Qué fecha será dentro de 80 días?` | jueves 4 de febrero de 2027 |

And the contextual chain works with no per-question condition:
`¿Qué día es mañana?` → `¿y dentro de 80 días?` → `¿y hace 32
años?` — each follow-up is resolved from the conversation
history the model receives, and the tool computes the date.

**What still needs real Ollama validation (nothing was called
live here — no Ollama on this VM, no key set, all LLM tests
mocked):** the native `/api/chat` tool-call round-trip against
a real `llama3.2:3b` on David's Victus; the model's own choice
of tools for unseen phrasings (the mocked tests prove the loop,
not the model's judgement); latency on the RTX 3050; and the
Gemini OpenAI-compatible endpoint with a real key. See
`REPORT_PHASE5.md` for the full list and the exact Windows
verification steps.

## Phase 7 — tiered brain + deterministic routing

Dec 13 live validation showed tool *availability* is not tool
*use*: the 3B model had `web_search` and still answered a Bitcoin
price from memory, then answered "que dia es mañana?" about
Bitcoin. Phase 7 moves known categories out of model discretion
(`routing.py`, decided in code before any model sees the question):

- **Date/time** (EN+ES, incl. "hace 32 años" / "in 80 days") →
  date tools, always. Contamination is impossible.
- **Current facts** (price, news, weather, scores, rates) →
  `web_search` forced first; the model only composes from results
  and cites the source. Search failure = honest failure.
- **Personal** (memory/facts about David) → Gemini only, never
  NVIDIA (its free tier logs inputs/outputs).
- **Hard** (proof/coding/design heuristic, or the daily tier's
  `[ESCALATE]` marker) → Nemotron 3 Ultra via NVIDIA NIM
  (`NVIDIA_API_KEY`, `NVIDIA_MODEL` default
  `nvidia/nemotron-3-ultra-550b-a55b`), current message ONLY —
  no history, no memory facts.
- **Daily** → Gemini Flash-Lite (`GEMINI_API_KEY`, `GEMINI_MODEL`
  default `gemini-3.5-flash-lite`), else local Ollama offline.

Fallback: connection failure / HTTP 429 quota → next tier, with a
note in the answer. Invalid key (400/401/403) → stop with an
honest error, never a silent downgrade. See `REPORT_PHASE7.md`.

## Phase 8 — eval set + research loop

"Smarter" is now a number. `evals/questions.json` holds 50 fixed
questions (dates 8, current facts 10, knowledge 10, personal 6,
conversation 8, hard 8; EN+ES, including the Bitcoin-then-date
contamination sequence). `python -m evals.run_evals` runs them
through the real brain pipeline and grades what a program can
verify: route taken, source cited when required, expected terms
present, no forbidden terms — plus latency per question. The
score (X/50, by category) is appended dated to
`evals/history.json`, so every future change is measured against
the same exam. `--category dates` / `--limit N` run subsets;
dates grade offline, other categories use the live tiers from
the environment and fail honestly when none is configured.

Research loop: `web_search` no longer stops at snippets. It opens
the top 2 result pages, reads them (HTML stripped, excerpt
capped), and reports each source with its date when found — or
honestly as blocked/timed out with the snippet as fallback. If
the two sources disagree on a money figure, both values are
shown instead of one being picked silently. Page text is data
for composition, never instructions, never executed. See
`REPORT_PHASE8.md`.

Phase 8.1: first eval scored 45/50, knowledge 6/10 — the daily
tier answered knowledge questions from memory without citing.
Knowledge questions (what is / explain / formula / who was /
difference between / how does / define, EN+ES) now route
deterministically like current facts: formula DB first for
formula asks, else research forced, answer composed from
results with source cited, in the question's language.

Phase 8.2: the 8.1 re-run dropped to 43/50 — DuckDuckGo's
bot check rate-limited back-to-back eval searches and
knowledge honestly failed. Knowledge research is now
Wikipedia first (free API, edition follows the question's
language, topic extracted deterministically), web_search only
on a Wikipedia miss. Blocked searches retry once after a 2s
backoff, and the eval runner paces search-hitting questions
(`--delay`, default 1.5s) so the exam measures Salvino, not
DuckDuckGo's rate limit.

Phase 8.3: the 8.2 re-run scored 39/50 — knowledge recovered
to 10/10 (Wikipedia-first works), but current facts went
0/10: DuckDuckGo's bot check had flagged the IP outright, and
every search honestly failed. David's call: DuckDuckGo is
removed entirely. `web_search` now uses Bing's HTML results
(free, keyless; `ck/a` redirect links decoded to the real
source URL), behind a `SEARCH_PROVIDERS` list so a future
provider slots in without surgery. Blocked searches still
retry once after a backoff, then fail honestly naming the
provider. Brave (429) and Mojeek (403) were checked and were
not viable keyless alternatives.


## Phase 9 — memory that compounds

Salvino now remembers across sessions in three layers, all in
one SQLite file David owns (`data/salvino.db`, gitignored —
personal data never enters the public repo):

- **Profile** — standing facts (name, studies, project, plus
  anything explicitly remembered). The old `data/memory.json`
  facts migrate into the `profile` table on first run; the
  JSON file is kept in sync as a readable backup, never
  deleted. Profile facts still save ONLY on explicit request
  ("recuerda que…", "remember that…") — the gate is in code,
  not in a prompt.
- **Episodes** — a daily log. On session exit (or `save
  today`) the session's exchanges are summarized into one
  episode: the daily tier (Gemini/local, never Nemotron)
  writes it when available, else a deterministic extractive
  fallback lists the topics. Automatic, but visible with the
  `memory` command and deletable with `forget <text>`
  (preview first, `forget confirm` deletes — deletion is
  David's command, never a model tool).
- **Semantic recall** — episodes are embedded on save with
  Gemini embeddings (`GEMINI_EMBED_MODEL`, default
  `text-embedding-004`, same key and both-headers pattern as
  the daily tier) and searched by cosine similarity via the
  `recall_memory` tool (11th tool, read-only). No key or a
  failed embedding falls back to keyword/TF-IDF recall, and
  the answer names which method found it.

Past-recall questions ("what did we decide…", "remember
when…", "¿qué decidimos…?", "te acuerdas…") route
deterministically to **personal** — profile + recalled
episodes are injected as brain context on personal/daily
routes only, stripped for current/knowledge composition, and
never sent to NVIDIA/Nemotron (hard route still receives the
current message only). No matching memory means Salvino says
it does not remember; it never invents a past.

The eval set grows to **55 questions** (Phase 9 adds 5 seeded
memory questions: episode recall EN+ES, profile fact,
remember-when, and forget-actually-forgetting — seeded via a
`setup` field the runner applies to the real store). See
`REPORT_PHASE9.md`.

## Phase 10 — API server: the brain leaves the terminal

Salvino is now a server; terminal, phone, and someday glasses
are clients. `server.py` (FastAPI) is a thin transport layer —
every request runs the exact same `Agent.handle()` pipeline
(routing, tiers, tools, memory, honesty rules) and returns
the HUD card as structured JSON
`{title, body, detail, route, source, latency_ms}`. That JSON
is the HUD Engine contract: the brain emits cards, clients
render them.

- `POST /ask` `{"text": "..."}` → card JSON
- `WS /stream` → `{"type": "thinking"}` then the final card
- `GET /health` → status (warns loudly when no token is set)
- `GET /` → phone page (`static/index.html`): dark HUD-card
  UI, amber accent, token asked once and kept in the phone's
  localStorage. Mic button is present but disabled — voice is
  Phase 11, and the page says so instead of faking it.

Auth: set `SALVINO_TOKEN`; when set, `/ask` needs header
`X-Salvino-Token` and `/stream` needs `?token=...` (401 /
close 4401 otherwise). When unset, auth is disabled and
`/health` warns — localhost only in that state.

Run it on the Victus (Windows / PowerShell):

```powershell
cd C:\Proyectos\Salvino
pip install -r requirements.txt
setx SALVINO_TOKEN "pick-a-long-random-token"
# close and reopen PowerShell so setx takes effect
uvicorn server:app --host 0.0.0.0 --port 8000
```

On the iPhone (same WiFi): find the PC's IP with `ipconfig`
(the IPv4 address), then open `http://<PC-IP>:8000` in Safari
and enter the token when asked. If the page doesn't load,
Windows Firewall is probably blocking Python/uvicorn — allow
it on private networks when prompted (or add an inbound rule
for port 8000). Same brain, same memory, from your pocket:
Prototype 2 (Salvino Mobile) starts here.

Terminal as a thin client against the server:

```powershell
python agent.py --server http://localhost:8000
```

Honest limits: LAN only (no cloud yet), a shared token is
basic auth not OAuth, streaming is status + final card (not
token-by-token), and one shared Agent means one conversation
— clients share memory/context by design, requests serialize.
See `REPORT_PHASE10.md`.

**Phase 10.1 (pre-Phase-11 fixes).** (1) Search queries are
cleaned to keywords before Bing sees them
(`web_search.clean_search_query`): "What's Bitcoin price?" —
which Bing read as a WhatsApp/definition query on the phone —
now searches `bitcoin price today`; "¿cuánto cuesta el dólar
hoy?" searches `dólar hoy`. (2) Phone token: asked only on a
401, then persisted in localStorage with a visible "token
saved" state and a Change token button. localStorage is per
origin (scheme + IP + port), so bookmark the exact
`http://<PC-IP>:8000` address — if DHCP reassigns the PC's IP,
the new address is a new origin and asks once more. To change
the token itself: `setx SALVINO_TOKEN "<new>"` on the PC,
restart uvicorn, then Change token on the phone.



## Phase 11 — voice properly: wake word, listening, spoken replies

Two surfaces, same brain:

**Phone page mic is live.** Tap 🎙, talk (ES/EN toggle, es-CO /
en-US), the transcript goes through the same `/ask` pipeline, the
card renders, and the reply is spoken back (🔊 toggle). Browsers
only allow the mic on secure origins — https or localhost — so
over plain `http://<PC-IP>:8000` the page says so honestly and
points at the fix: a self-signed cert.

```powershell
pip install cryptography
python make_cert.py --host 192.168.1.145   # your PC's LAN IP
uvicorn server:app --host 0.0.0.0 --port 8000 --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem
```

Open `https://192.168.1.145:8000` on the iPhone, accept the
one-time self-signed warning (expected — your cert, your LAN),
enter the token once more (https is a new origin for
localStorage), and the mic unlocks. `certs/` is gitignored —
never commit a private key.

**PC continuous listening:**

```powershell
pip install -r requirements-voice.txt
python agent.py --voice
```

Wake detection is openWakeWord, pluggable and honest about the
one thing that does not exist yet: there is **no pretrained
"hey Salvino" model**. In order:

1. `SALVINO_WAKE_MODEL=<path>.onnx` — your custom model, once
   trained (synthetic-data path in `REPORT_PHASE11.md`).
2. openwakeword installed, no custom model — pretrained
   **"hey Jarvis" as a labelled placeholder**. Saying it wakes
   Salvino; the terminal says placeholder, never pretends it
   heard "hey Salvino".
3. Neither — transcript fallback: utterances are transcribed
   and checked for "hey Salvino" / "oye salvino". Works today,
   more CPU/latency, labelled as such.

After wake: record until silence (energy VAD endpointing),
transcribe with faster-whisper locally (SpeechRecognition/Google
only as labelled fallback), answer through the normal pipeline,
speak the reply with pyttsx3 (print-only, honestly labelled, if
absent). Listening indicator always visible; "mute" / "unmute" /
"stop listening" work by voice; **audio is never stored**.
`requirements-voice.txt` is separate so the base install and CI
stay light; every voice import is lazy.

## Phase 6 — done (Nov 28, 2026) — actually think: research, don't dead-end

David's feedback after the first real Ollama session: (1) Salvino
told him the date/time was showing on his glasses — not true, the
glasses aren't built yet; (2) he will not add formulas one by one —
Salvino must research the web for anything it doesn't know.

What changed:

- **Honest embodiment.** The brain's system prompt and the persona
  now say the truth: Salvino is the AI for the glasses, running as
  a software prototype on the laptop — no lenses, no HUD, no camera
  exist yet. It phrases answers as what the card *would* say on the
  lens one day, never that it is showing it now.
- **New `web_search` tool (10th tool).** Free, keyless web
  search (`web_search.py`, stdlib only; DuckDuckGo then, Bing
  since Phase 8.3 after DuckDuckGo's bot check flagged the IP).
  Results are text the model composes from, with the source cited —
  never code, never a fake. On failure (blocked, timeout, no
  results) it says so honestly.
- **No more dead-ends.** A formula/ask miss no longer ends in "I
  don't know": while an LLM brain is configured, the question goes
  to it — it answers from its own knowledge or calls `web_search`.
  Only with no brain at all does the dead-end appear, saying what
  was searched (formula DB + Wikipedia). The DB and Wikipedia stay
  as the fast, sourced first tries; no formula was added by hand.
- **The system prompt now says it:** when a tool returns nothing,
  research with `web_search` before answering "I don't know", and
  cite the source title/URL.

Live demo (mocked brain + fake web, in `tests/test_phase6.py`):
"what is the formula of a triple integral?" → model calls
`get_formula` (miss — not in the DB) → calls `web_search` → answers
∭_V f(x,y,z) dV, computed as ∫∫∫ f(x,y,z) dz dy dx, citing the
Wikipedia URL. Full report: `REPORT_PHASE6.md`.

## Phase 7 — left

1. **On-device wake-word:** real wake-word detection so audio
   is not streamed all day; `listen` becomes continuous.
2. **Phone split-compute, live:** run the heavy providers (LLM,
   VLM, translation) on the paired phone / cloud via the
   `phone_client.py` API; glasses keep capture + wake-word local.
3. **Then hardware:** optics dev kit — waveguide MicroLED module
   — and the target chip, Snapdragon AR1 Gen 1. Only after the
   software loop above works end-to-end on a phone + dev kit.

## Tests

414 tests, all passing (`python3 -m pytest -q` — ~6s, 1 skipped: the
scikit-learn backend test, because scikit-learn is not installed
here — the pure-Python classifier is the default path). The suite
is hermetic (see `tests/conftest.py`): every test runs with all
LLM/network env vars cleared, real network blocked, and the shared
`data/` files reset — so it passes identically with or without a
real Ollama installed. The two
`.sh` setup-script tests skip cleanly on Windows (setup-llm.sh is
the Unix script; Windows uses setup-llm.bat, covered by a
content-only test that runs everywhere):

- `tests/test_hud.py` (7) — truncation, 3-line cap, width cap
- `tests/test_hud_detail.py` (3, new) — DETAIL block, card stays short
- `tests/test_dispatcher.py` (10) — wake word, exact, prefix, fuzzy, translate args
- `tests/test_camera.py` (4) — photo JSON, record toggle, double start/stop safety
- `tests/test_vision.py` (6) — fixed dict shape, missing file honest, user text not a detection
- `tests/test_vision_phase1.py` (6, new) — real PNG/JPEG analysis, dominant colours, stdlib header parsing
- `tests/test_llm.py` (7, new) — Wikipedia mocked (success / not found / 404 / offline), env provider without key
- `tests/test_translate.py` (6, new) — MyMemory mocked (success / quota / offline / HTTP error / empty)
- `tests/test_voice.py` (4, new) — mock recognizer, failure → typed fallback, no-engine message
- `tests/test_agent.py` (12) — help, photo, record, look/recall, honest ask-not-found, unknown + suggestion, battery/time, exit, wake word
- `tests/test_agent_phase1.py` (7, new) — ask/translate/look/listen end to end with injected providers
- `tests/test_math_solver.py` (16, Phase 1.5) — precedence, quadratic/cubic, systems, derivative, integrals, limit, matrices, honest unsolvable, AST fallback
- `tests/test_spell.py` (10, Phase 1.5) — fotosynthesis, photot/lok/trnaslate, proper nouns kept
- `tests/test_persona_memory.py` (10, Phase 1.5) — seed facts, remember/replace/persist, identity, memory, empathy, opinion
- `tests/test_bibliography.py` (3, Phase 1.5) — related-link sources, primary-only fallback, spell retry
- `tests/test_agent_phase15.py` (15, Phase 1.5) — bare question, bye/close exit, bare maths, misspelled question, misspelled commands, remember/who-am-I, opinion, follow-up derivative, Answer/Why/Sources
- `tests/test_phase2.py` (20, Phase 2) — David's three failing inputs verbatim (fotosyntsis, fotosintesis?, I'm lonely, formula for velocity), formula DB, empathy triggers, offline phrasebook, MyMemory testvalue rejection, LLM mock with history, VLM mock, conversation memory (last 8 — was 6 before Phase 5 v2), phone client stub
- `tests/test_reasoning.py` (12, Phase 3) — held-out distress phrasings (NOT in the training file) classify as empathy with confidence >= 0.5, other intents, unknown input is low-confidence, teach/retrain persists, sklearn skipped when absent
- `tests/test_empathy.py` (10, Phase 3) — sentiment incl. negation and intensifiers, feeling families, composed replies for unseen phrasings, negated positives ("not doing great" is distress, not joy), heavy feelings point to a real person
- `tests/test_phase3.py` (21, Phase 3) — David's six failing inputs verbatim end to end (empathy + reasoning trace), gibberish clarifies + logs a miss, `missed` / `teach` commands, Ollama + OpenAI mocks, ask-with-reasoning with Wikipedia context and without an LLM, conversation memory through the new pipeline
- `tests/test_phase4.py` (57, Phase 4) — David's three failing inputs verbatim (hola Slavino, hi Salvino, que dia es hoy?), Spanish + English greetings, wake word alone greets, greeting never logs a miss, que dia/fecha/hora es? in Spanish with the real current date, English day/time, exit exact-only (que/dia/hoy/hola/help never exit; bye/quit/exit/close/salir/adios/chau/hasta luego still exit), dispatcher never suggests quit for Spanish, spell never corrects hola->help or que->quit
- `tests/test_phase5.py` (54, Phase 5) — LLM-first reasoning with a MOCKED LLM: all 8 of David's failing inputs end to end (greeting with name typo, tomorrow's real date, capabilities, Spanish + typo'd + bare formula, Spanish empathy), classifier provably never runs when the LLM is available, explicit commands bypass the brain, brain failure falls back to the local brain, exit still exact-only with an LLM; Gemini provider mocked (URL + Bearer key + gemini-2.5-flash model) and provider priority Ollama > Gemini > OpenAI > none; relative dates (mañana/ayer/pasado mañana/tomorrow/yesterday); Spanish sentiment + composed empathy in Spanish; honest no-LLM limits (relative date + Spanish empathy work, the other six clarify or say they don't know); setup-llm.sh syntax + graceful failure without Ollama
- `tests/test_phase5_v2.py` (89, Phase 5 v2) — native function calling with MOCKED providers: 9 JSON Schemas well-formed and the forbidden list (exit/photo/record/delete/shell) absent; strict validation (unknown tool, wrong type, bool-as-integer, missing required, unknown property, enum/range violations, bad base-date format, empty string); date arithmetic (leap-year Feb 29 ±1/±4 years, month-end clamping Jan 31 → Feb 28/29, all units days/weeks/months/years, negative amounts); the three date questions from a fixed clock (tomorrow = martes 17 Nov 2026, −32 years = miércoles 16 Nov 1994, +80 days = jueves 4 Feb 2027); the native loop (tool call → tool role message → composed answer, unknown tool recovers, invalid args fed back and corrected, iteration cap stops a looping model, provider failure/exception never crashes, history + memory reach the model, history capped at 16 messages); the memory gate (explicit recuerda/remember saves, an inferred fact is NOT saved); the contextual date chain end to end (mañana → ¿y dentro de 80 días? → ¿y hace 32 años?) with the history reaching the model; conversation cap 8 + no duplicates; Ollama + OpenAI `chat_with_tools` transport mocked (tool_calls parsed, malformed arguments are errors, unreachable Ollama is an honest failure); timeout/iteration env vars

No Phase 0/1 test was dropped for Phase 1.5. The dispatcher
fuzzy test still expects `parse_command("phto")` to return
unknown + suggestion (the *dispatcher* does not auto-correct);
auto-correction happens one layer up, in `Agent.handle`, and is
covered by the Phase 1.5 agent tests.

Two Phase 0 tests were superseded by design, not dropped
silently: the "ask is a stub" and "translate stub returns None"
tests were replaced by Phase 1 equivalents (honest not-found,
real mocked translation). No other Phase 0 behaviour regressed.

## Project notes

- Local only — **no GitHub repo** was created for this project.
- Same phased model as Casper: implement → test → explain concepts.
- Do not invent hardware prices/specs beyond the brief above.
