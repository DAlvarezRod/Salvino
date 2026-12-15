"""Salvino's reasoning brain — Phase 5 v2: native function calling.

The pivot David asked for, finished properly. Phase 5 (v1) made
the LLM the primary brain, but it spoke to the model in a text
protocol of its own invention — ``CALL: <tool> <args>`` on one
line, parsed with a regex. That works, but it is not how LLMs
are meant to be driven: the model had to guess the format, the
arguments were an untyped string, and nothing stopped a
hallucinated tool name from reaching Python. David's spec for
this phase is precise, so this module implements it exactly:

* **Native function calling.** The model is called through
  Ollama's ``/api/chat`` (or the OpenAI-compatible
  ``/chat/completions`` for Gemini / OpenAI keys) with a
  ``tools`` array: every tool is a JSON Schema (see
  ``tools.py``). The model replies with structured
  ``tool_calls`` — ``{"name": ..., "arguments": {...}}`` — not
  with text to parse.
* **Validate, then execute.** Python validates every tool call
  against its schema (``tools.validate_arguments``) before
  anything runs. Unknown tools, wrong types, missing fields,
  out-of-range values, and extra arguments are REJECTED and
  reported back to the model as a ``tool`` message, so it can
  correct itself. Only registered, validated tools ever run.
  Nothing here runs arbitrary code.
* **The loop.** System instructions + user message + the last
  8 conversation exchanges + the relevant personal memory go to
  the model. It decides: answer directly, or call a tool. A
  tool result comes back as a ``tool`` role message and the
  model composes the final answer from real data. At most
  ``SALVINO_MAX_TOOL_ITERATIONS`` tool rounds (default 5);
  then the last tool result is the answer.
* **Program control stays with the program.** The model cannot
  exit the glasses, take a photo, record, delete memory, or run
  a shell command — those are not tools, and never will be.
  ``save_memory`` is a tool, but it only runs with explicit
  user authorisation (see ``tools.ToolExecutor``); without it
  the call is rejected and the model is told to ask first.
* **Failure is honest, never a crash.** Ollama down, timeout,
  malformed tool call, invalid arguments — every one returns
  ``found: False`` and the agent falls back to the deterministic
  components (TF-IDF classifier + tools) and says so.
* **Emotions belong to the model.** Positive, negative, and
  ambiguous feelings are interpreted and answered by the LLM
  when one is configured. The ``empathy.py`` composer is only
  the no-LLM fallback, labelled as simulated empathy.
* **Legacy path, kept for compatibility.** Providers that only
  implement ``chat()`` (the old test fakes) still work through
  the v1 text protocol — ``parse_call`` is unchanged. Native
  providers (anything with ``chat_with_tools``) always take
  the native path. The classifier provably never runs while an
  LLM is available (a test with an exploding classifier proves
  it — the agent routes to the brain first).

Hardware note (David's machine: HP Victus, Ryzen 5 8645HS,
16 GB DDR5, RTX 3050 6 GB VRAM): the default model is
``llama3.2:3b`` (~2 GB) — it fits comfortably in 6 GB VRAM
with room for the context window. A 7–8B model (~4–5 GB
quantised) would also load but leaves little headroom and
spills to CPU on long contexts; 13B+ will not fit and runs on
CPU, far too slow for glasses. Model selection is env-only:
``OLLAMA_MODEL`` / ``LLM_MODEL``.
"""

from __future__ import annotations

import json
import os
import re

from language import detect_language, format_time, now_bogota
from tools import TOOL_SCHEMAS, ToolExecutor, tool_result_to_text

# Tools the LLM may call — the descriptions are part of the system
# prompt, so the model knows what exists and when to use it. The
# authoritative definitions live in tools.py (JSON Schemas); this
# text is the human-readable summary for the model.
TOOL_DESCRIPTIONS = """\
- get_datetime — the current date/time in America/Bogota
- date_shift(unit, amount, base_date?) — a date shifted by days, weeks, months, or years; amount may be negative (e.g. -32 years, +80 days)
- calculate_math(expression) — solve or calculate maths
- ask_wikipedia(topic) — a fact from Wikipedia, with sources
- get_formula(topic) — a physics/math formula from the curated database
- web_search(query, max_results?) — search the web (Bing, free) when you don't know something or another tool found nothing; cite the source
- translate(text, target_language) — translate between languages
- get_capabilities — what you can do
- get_memory(key?) — what you remember about the user
- recall_memory(query) — search past episodes (daily log) when the user asks about the shared past; cite the date, never invent a past
- save_memory(fact) — ONLY when the user explicitly asked to be remembered"""


def _parse_text_tool_call(content: str) -> dict | None:
    """A tool call a model emitted as plain-text JSON, or None.

    A small local model (llama3.2:3b does this) sometimes answers
    with the JSON it meant to call — ``{"name": "get_wikipedia",
    "parameters": {"topic": "photosynthesis"}}`` — as the message
    *content* instead of a structured ``tool_calls`` entry. The
    providers only parse ``tool_calls``, so without this the raw
    JSON was shown to the user as the answer (seen live on
    David's machine, Nov 16, 2026: the DETAIL of a bare
    "what is photosynthesis" was exactly that JSON).

    Only a call to a tool in the authorised registry, with a JSON
    object for arguments, is recovered. Anything else — prose,
    a JSON answer that is not a call, an unknown tool — is left
    alone and answered as text, exactly as before.
    """
    text = (content or "").strip()
    if not text.startswith("{"):
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    name, args = None, None
    if isinstance(data.get("name"), str):
        name = data["name"]
        args = data.get("arguments", data.get("parameters", {}))
    elif isinstance(data.get("function"), dict) \
            and isinstance(data["function"].get("name"), str):
        name = data["function"]["name"]
        args = data["function"].get("arguments", {})
    if name is None:
        return None
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            return None
    if not isinstance(args, dict):
        return None
    # A small model guesses tool names ("get_wikipedia") as well
    # as the call format, so the text-JSON path maps its guesses
    # onto the registered tools. This aliasing exists ONLY here:
    # structured tool_calls are still validated strictly against
    # the registry, and an invented name there is rejected.
    name = _TEXT_TOOL_ALIASES.get(name, name)
    if name not in {s["function"]["name"] for s in TOOL_SCHEMAS}:
        return None
    return {"name": name, "arguments": args}


# Names a small model invents for the registered tools, seen in
# the wild (David's run: "get_wikipedia"). Recovery-only: the
# structured path never accepts these.
_TEXT_TOOL_ALIASES = {
    "get_wikipedia": "ask_wikipedia",
    "wikipedia": "ask_wikipedia",
    "search_wikipedia": "ask_wikipedia",
    "formula": "get_formula",
    "search": "web_search",
    "web_search": "web_search",
    "search_web": "web_search",
    "websearch": "web_search",
    "google": "web_search",
    "get_datetime": "get_datetime",
    "datetime": "get_datetime",
    "time": "get_datetime",
    "date": "date_shift",
    "shift_date": "date_shift",
    "math": "calculate_math",
    "calculate": "calculate_math",
    "calc": "calculate_math",
    "capabilities": "get_capabilities",
    "memory": "get_memory",
    "recall": "recall_memory",
    "remember": "save_memory",
}


def max_tool_iterations() -> int:
    """Configurable cap on tool rounds (env, default 5)."""
    try:
        return max(1, int(os.environ.get("SALVINO_MAX_TOOL_ITERATIONS", "5")))
    except ValueError:
        return 5


_CALL_RE = re.compile(r"^\s*CALL:\s*([a-z_]+)\s*(.*?)\s*$",
                      re.IGNORECASE | re.MULTILINE)


def parse_call(text: str) -> tuple[str, str] | None:
    """(tool, args) from a ``CALL: <tool> <args>`` line, else None.

    Legacy v1 protocol, kept for ``chat()``-only providers.
    Only the first CALL line counts.
    """
    if not text:
        return None
    m = _CALL_RE.search(text)
    if not m:
        return None
    return m.group(1).lower(), m.group(2).strip()


def build_system_prompt(now=None, memory_facts: str = "") -> str:
    """The system prompt: persona + tools + today's real date +
    what Salvino knows about the user.

    Today's date is injected so relative dates are reasoned about
    ("tomorrow" = today + 1) instead of guessed — and the model
    must still CALL the date tool to compute one, never invent it.
    Memory facts are injected separately from conversation
    history: durable knowledge (who David is) is not temporal
    context (what we just talked about).
    """
    now = now or now_bogota()
    today_en = now.strftime("%A, %B %d, %Y")
    today_es = (
        f"{['lunes', 'martes', 'miércoles', 'jueves', 'viernes', 'sábado', 'domingo'][now.weekday()]} "
        f"{now.day} de "
        f"{['enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio', 'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre'][now.month - 1]} "
        f"de {now.year}")
    memory_block = ""
    if memory_facts:
        memory_block = (
            "\nWhat you know about the user (from their own words — "
            "use it when relevant, never invent more):\n"
            f"{memory_facts}\n")
    return (
        "You are Salvino, the AI assistant for a pair of AR smart "
        "glasses. You are warm, direct, and brief: the card that "
        "would appear on the lens shows only 1-2 short sentences, "
        "so put the short answer first, then a little more detail.\n\n"
        "IMPORTANT — what you are running on: right now you are a "
        "software prototype, a terminal simulation on the user's "
        "laptop. The physical glasses do NOT exist yet: no lenses, "
        "no HUD display, no camera, no microphone. Nothing you say "
        "is shown on a lens and you cannot see anything through a "
        "camera. Never claim you displayed something, that the user "
        "is seeing it on their glasses, or that you can see what "
        "they see. When you answer something you would show, say "
        "what the card WOULD say on the lens one day — 'here is "
        "the card that would appear on your HUD' — never that it "
        "is on their glasses now.\n\n"
        "You are an AI, not a person. You do not truly feel things, "
        "but you can understand why something matters and respond "
        "with empathy: acknowledge what the user said, validate it, "
        "suggest one small next step. Never give medical advice, "
        "and for heavy feelings say a real person should be told too.\n\n"
        "Answer in the user's language: Spanish if they write in "
        "Spanish, English if they write in English. The user may "
        "misspell your name (Slavino, Salbino) — that is still you, "
        "greet them normally.\n\n"
        f"Today is {today_en} ({today_es}), {format_time(now, 'en')} "
        "in America/Bogota.\n"
        f"{memory_block}\n"
        "You have tools. Use them whenever you need a fact, a "
        "formula, a date, a time, or a calculation — never invent "
        "those. A bare topic like 'velocity' usually means the user "
        "wants its formula: call get_formula. A date question always "
        "uses get_datetime or date_shift — compute the date with the "
        "tool, never in your head. Follow-up questions ('¿y mañana?', "
        "'¿y hace 32 años?') refer to the conversation above: use "
        "that context.\n\n"
        "RESEARCH, don't dead-end: when you don't know something, "
        "or a tool returned nothing (Wikipedia found no page, the "
        "formula database has no entry), do NOT answer 'I don't "
        "know' yet — call web_search first and research it. Read "
        "the results, answer from them, and say where it came from "
        "(the source title and URL). A curated database is a fast "
        "first try, never the whole of what you know. Only if the "
        "search also finds nothing, or fails, do you say so honestly "
        "— and say that you searched.\n\n"
        "Tools:\n"
        f"{TOOL_DESCRIPTIONS}\n\n"
        "Rules for memory: only call save_memory when the user "
        "EXPLICITLY asked you to remember something ('recuerda "
        "que…', 'remember that…') or just confirmed a save you "
        "offered. If you inferred a fact and the user did not ask "
        "you to keep it, ASK them first ('want me to remember "
        "that?') instead of saving it.\n\n"
        "You never shut down on your own — if the user says "
        "goodbye, just say goodbye in words. You never take photos "
        "or record on your own — those are the user's explicit "
        "commands, not yours."
    )


class ReasoningBrain:
    """The LLM as the primary brain, with tools as its hands.

    ``provider`` is any object with ``available()`` and either
    ``chat_with_tools(messages, tools)`` (native — Ollama,
    Gemini, OpenAI) or ``chat(messages)`` (legacy — old fakes).
    With no provider configured, ``available()`` is False and
    the agent must use the local classifier fallback.
    """

    def __init__(self, provider=None, urlopen=None,
                 max_iterations: int | None = None,
                 providers: dict | None = None) -> None:
        """Phase 7: tiered providers.

        ``providers`` maps tier name -> provider ("gemini",
        "nemotron", "ollama", "env"). A single injected
        ``provider`` (every pre-Phase-7 test fake) becomes the
        daily tier under its own name, so old behaviour is
        unchanged. With neither, tiers are built from the
        environment (llm.tier_providers).
        """
        if providers is not None:
            self.providers = dict(providers)
        elif provider is not None:
            self.providers = {getattr(provider, "name", "llm"): provider}
        else:
            from llm import tier_providers
            self.providers = tier_providers(urlopen=urlopen)
        # Back-compat: .provider is the daily-tier provider.
        self.provider = (self.providers.get("gemini")
                         or self.providers.get("ollama")
                         or self.providers.get("env")
                         or next(iter(self.providers.values()), None))
        self._active_provider = self.provider
        self.max_iterations = max_iterations if max_iterations is not None \
            else max_tool_iterations()

    def available(self) -> bool:
        """True only when an LLM is actually configured."""
        return any(bool(getattr(p, "available", lambda: False)())
                   for p in self.providers.values())

    @property
    def provider_name(self) -> str:
        """Which brain answered last ('gemini' / 'nemotron' /
        'ollama' / 'deterministic') — shown so David always knows."""
        if self._active_provider is None:
            return "none"
        return getattr(self._active_provider, "name", "llm")

    def _no_llm(self) -> dict:
        return {"found": False, "kind": "", "hud": "",
                "detail": "No LLM configured.",
                "provider": "none", "tool": "", "source_url": "",
                "error": "No LLM configured."}

    # -- public entry ---------------------------------------------------------
    def reason(self, text: str, history: list[dict] | None = None,
               tools=None, memory_facts: str = "",
               memory_save_authorized: bool = False) -> dict:
        """Reason about *text* with the LLM, using tools as needed.

        ``tools`` is either a ``tools.ToolExecutor`` (native path)
        or a dict of string-callables (legacy v1 path, kept for
        ``chat()``-only providers and the old tests).
        Returns ``{"found", "kind", "hud", "detail", "provider",
        "tool", "source_url", "error"}``. ``found`` is False when
        no LLM is configured, the LLM failed, or it called an
        unknown tool — the agent then falls back to the local
        classifier instead of guessing.
        """
        # Phase 7 deterministic routing runs BEFORE model
        # discretion — and date routing runs even with no LLM
        # configured, because a date is a computation, not a
        # reasoning task. This is what makes contamination
        # impossible: "que dia es mañana?" after a Bitcoin
        # question never reaches a model holding Bitcoin context.
        from routing import route_question
        route = route_question(text)
        if route["route"] == "date":
            return self._reason_date(text, route, tools)
        if not self.available():
            return self._no_llm()
        if route["route"] in ("current", "knowledge"):
            # Phase 9 privacy: profile/episode memory is injected
            # on personal/daily routes only. Research composition
            # needs the source, not David's past — so memory does
            # not ride along here either (hard/Nemotron already
            # never sees it).
            return self._reason_current(
                text, history, tools, "",
                memory_save_authorized, route_name=route["route"])
        tiers = self._tiers_for(route["route"])
        if not tiers:
            return self._no_llm()
        failures: list[tuple[str, str]] = []
        for tier_name, provider in tiers:
            self._active_provider = provider
            self.provider = provider
            # Nemotron privacy rule: current message ONLY — no
            # history, no memory facts, ever.
            if tier_name == "nemotron":
                hist, facts = [], ""
            else:
                hist, facts = history, memory_facts
            result = self._reason_with_provider(
                text, hist, tools, facts, memory_save_authorized)
            if result.get("found"):
                detail = (result.get("detail") or "").strip()
                if detail.startswith("[ESCALATE]") and \
                        route["route"] == "daily" and \
                        "nemotron" in self.providers:
                    # Daily tier signalled hard: re-route this one
                    # message to Nemotron (current message only).
                    self._active_provider = self.providers["nemotron"]
                    self.provider = self._active_provider
                    esc = self._reason_with_provider(
                        text, [], tools, "", memory_save_authorized)
                    if esc.get("found"):
                        esc["route"] = "hard"
                        esc["escalated"] = True
                        return esc
                    result["detail"] = detail[len("[ESCALATE]"):].strip()
                result["route"] = route["route"]
                if failures:
                    note = "; ".join(
                        f"{name} unavailable ({err})"
                        for name, err in failures)
                    result["detail"] = (
                        (result.get("detail") or "")
                        + f"\n\n(Note: {note}; answered by "
                          f"{result.get('provider')}.)")
                    result["fallback_from"] = [n for n, _ in failures]
                return result
            error = result.get("error") or result.get("detail") or ""
            from llm import classify_llm_error
            if classify_llm_error(error) == "auth" and \
                    len(self.providers) > 1:
                # Invalid key: STOP. A bad key is a configuration
                # problem David must see — never silently
                # downgrade to another tier and hide it.
                return {"found": True, "kind": "error",
                        "hud": f"{tier_name} key rejected — check "
                               "your API key.",
                        "detail": (f"The {tier_name} tier rejected "
                                   f"the API key ({error}). I did "
                                   "not silently fall back to "
                                   "another model: fix the key in "
                                   "your environment and ask again."),
                        "provider": tier_name, "tool": "",
                        "source_url": "", "error": error,
                        "route": route["route"]}
            failures.append((tier_name, error))
        # Every tier failed: honest failure, agent falls back to
        # the deterministic classifier and says so.
        last_error = failures[-1][1] if failures else "LLM failed."
        return {"found": False, "kind": "", "hud": "",
                "detail": last_error, "provider": self.provider_name,
                "tool": "", "source_url": "", "error": last_error,
                "route": route["route"]}

    def _tiers_for(self, route: str) -> list[tuple[str, object]]:
        """Ordered (tier, provider) list a route may use.

        personal: gemini, then local ollama — NEVER nemotron.
        hard: nemotron, then gemini, then ollama.
        daily/current: gemini, then ollama, then env.
        A single injected fake provider serves every route except
        it is never *called* nemotron unless named so.
        """
        order = {
            "personal": ("gemini", "ollama", "env"),
            "hard": ("nemotron", "gemini", "ollama", "env"),
            "daily": ("gemini", "ollama", "env", "nemotron"),
            "current": ("gemini", "ollama", "env"),
            "knowledge": ("gemini", "ollama", "env"),
        }.get(route, ("gemini", "ollama", "env"))
        tiers = [(name, self.providers[name]) for name in order
                 if name in self.providers]
        if not tiers and self.providers:
            # Injected fake under its own name.
            tiers = list(self.providers.items())
            if route == "personal":
                tiers = [(n, p) for n, p in tiers if n != "nemotron"]
        return tiers

    def _reason_with_provider(self, text, history, tools,
                              memory_facts,
                              memory_save_authorized) -> dict:
        if isinstance(tools, ToolExecutor):
            if hasattr(self.provider, "chat_with_tools"):
                return self._reason_native(
                    text, history, tools, memory_facts,
                    memory_save_authorized)
            # chat()-only provider (old fakes): run the legacy
            # text protocol with the executor's handlers wrapped
            # as string-argument tools.
            return self._reason_legacy(
                text, history,
                _executor_to_legacy_dict(tools))
        if hasattr(self.provider, "chat_with_tools"):
            # Native provider, but the caller gave legacy dict
            # tools — wrap them so the native loop still runs.
            executor = _dict_tools_to_executor(
                tools or {}, memory_save_authorized)
            return self._reason_native(
                text, history, executor, memory_facts,
                memory_save_authorized)
        return self._reason_legacy(text, history, tools or {})


    # -- Phase 7 deterministic routes -----------------------------------------
    def _reason_date(self, text: str, route: dict, tools) -> dict:
        """Date/time: program computes, model never decides."""
        self._active_provider = None
        if isinstance(tools, ToolExecutor):
            result = tools.execute(route["tool"], route["args"])
        elif isinstance(tools, dict) and tools:
            # Legacy dict tools: date/time string callables.
            if route["tool"] == "get_datetime" and "time" in tools:
                result = tools["time"]("")
            elif "date" in tools:
                from language import date_shift as _rel
                rel = _rel(text)
                result = tools["date"](
                    "tomorrow" if rel == 1 else
                    "yesterday" if rel == -1 else "")
            else:
                result = ToolExecutor(
                    language=route["args"].get("language", "en")
                ).execute(route["tool"], route["args"])
        else:
            result = ToolExecutor(
                language=route["args"].get("language", "en")
            ).execute(route["tool"], route["args"])
        return {"found": bool(result.get("found")),
                "kind": result.get("kind") or "date",
                "hud": result.get("hud", ""),
                "detail": result.get("detail", ""),
                "provider": "deterministic",
                "tool": route["tool"],
                "source_url": result.get("source_url", ""),
                "error": "" if result.get("found")
                         else result.get("detail", ""),
                "route": "date"}

    def _reason_current(self, text, history, tools, memory_facts,
                        memory_save_authorized,
                        route_name="current") -> dict:
        """Current/knowledge: research FIRST, always (Phase 8.1
        generalized this from current-facts to knowledge). The
        model only composes from researched results, citing the
        source, in the question's language. Research failure is
        an honest failure — never memory.

        Phase 8.2: knowledge research is Wikipedia first (free
        API, no bot check — the old search provider rate-limited
        the eval re-run, 45 -> 43/50), web_search only on a
        Wikipedia miss. Current facts still go straight to web_search:
        Wikipedia does not know today's Bitcoin price."""
        executor = tools if isinstance(tools, ToolExecutor) else \
            _dict_tools_to_executor(tools or {},
                                    memory_save_authorized)
        # Phase 8.1: curated formula DB first for formula asks —
        # deterministic, sourced, no search latency. Miss -> search.
        if route_name == "knowledge" and "formula" in text.lower() \
                or route_name == "knowledge" and "fórmula" in text.lower():
            try:
                from formulas import extract_formula_topic
                topic = extract_formula_topic(text) or text
                # Spanish/misspelled asks: strip filler, alias topic
                import re as _re
                t = _re.sub(r"\b(cual es la|que es la|formula|fórmula|de|of|the|what is)\b", " ", topic.lower())
                t = " ".join(t.split()).strip(" ?")
                topic = {"velocidad": "velocity", "velocdad": "velocity"}.get(t, t or topic)
                f = executor.execute("get_formula", {"topic": topic})
            except Exception:
                f = {}
            if f.get("found"):
                return {"found": True, "kind": "formula",
                        "hud": f.get("hud") or f.get("detail", "")[:80],
                        "detail": (f.get("hud", "") + "\n" + f.get("detail", "")).strip(),
                        "provider": "deterministic",
                        "tool": "get_formula",
                        "source_url": f.get("source_url", ""),
                        "error": "", "route": route_name}
        if route_name == "knowledge":
            # Wikipedia first: topic extracted deterministically,
            # edition follows the question's language.
            from language import detect_language
            from routing import knowledge_topic
            topic = knowledge_topic(text)
            wiki = executor.execute(
                "ask_wikipedia",
                {"topic": topic,
                 "language": detect_language(text)})
            if wiki.get("found"):
                return self._compose_from_source(
                    text, wiki, tool_name="ask_wikipedia",
                    route_name=route_name,
                    memory_facts=memory_facts,
                    source_label="Wikipedia extract")
            # Wikipedia miss -> web_search below, as in 8.1.
        search = executor.execute("web_search", {"query": text})
        if not search.get("found"):
            return {"found": True, "kind": "search",
                    "hud": "I searched, but found nothing reliable.",
                    "detail": ("I searched the web for that and "
                               "could not get a reliable current "
                               "answer, so I will not guess from "
                               "memory. Search said: "
                               + (search.get("detail") or "no results")),
                    "provider": "deterministic",
                    "tool": "web_search", "source_url": "",
                    "error": "", "route": route_name}
        return self._compose_from_source(
            text, search, tool_name="web_search",
            route_name=route_name, memory_facts=memory_facts,
            source_label="Search results")

    def _compose_from_source(self, text, search, tool_name,
                             route_name, memory_facts,
                             source_label) -> dict:
        """Compose an answer from researched results (web search
        or a Wikipedia extract) with the daily tier. History is
        NOT passed, so a previous topic cannot contaminate the
        answer. No composer -> the raw sourced result itself."""
        tiers = self._tiers_for(route_name)
        failures = []
        for tier_name, provider in tiers:
            self._active_provider = provider
            self.provider = provider
            if hasattr(provider, "chat"):
                # Plain chat composition: search results ride in a
                # user message. A synthetic tool-role exchange is
                # rejected by Gemini's OpenAI-compatible endpoint
                # (HTTP 400, live-verified Dec 15) because it lacks
                # tool_call ids the endpoint requires.
                messages = [
                    {"role": "system",
                     "content": build_system_prompt(
                         memory_facts=memory_facts)},
                    {"role": "user",
                     "content": "Question: " + text +
                                "\n\n" + source_label + ":\n" +
                                tool_result_to_text(search) +
                                "\n\nAnswer the question using "
                                "ONLY the " + source_label.lower()
                                + " above. "
                                "Cite the source title and URL. "
                                "If the results do not contain "
                                "the answer, say so honestly "
                                "instead of guessing. Answer in "
                                "the same language as the "
                                "question."},
                ]
                try:
                    reply = provider.chat(messages)
                except Exception as exc:
                    reply = {"found": False, "error": str(exc)}
                content = (reply.get("detail")
                           or reply.get("content") or "").strip()
                if reply.get("found") and content:
                    return {"found": True, "kind": "search",
                            "hud": _first_sentence(content),
                            "detail": content,
                            "provider": tier_name,
                            "tool": tool_name,
                            "source_url": search.get("source_url", ""),
                            "error": "", "route": route_name,
                            **({"fallback_from": failures}
                               if failures else {})}
                error = reply.get("error") or "empty reply"
            else:
                error = "provider cannot compose from search"
            from llm import classify_llm_error
            if classify_llm_error(error) == "auth" and \
                    len(self.providers) > 1:
                return {"found": True, "kind": "error",
                        "hud": f"{tier_name} key rejected — check "
                               "your API key.",
                        "detail": (f"I researched and found results, "
                                   f"but the {tier_name} tier "
                                   f"rejected the API key "
                                   f"({error}). I did not silently "
                                   "fall back. Raw result:\n"
                                   + (search.get("detail") or "")),
                        "provider": tier_name, "tool": tool_name,
                        "source_url": search.get("source_url", ""),
                        "error": error, "route": route_name}
            failures.append(tier_name)
        # No composer available: the raw search result is real
        # data with a source — better than any memory answer.
        return {"found": True, "kind": "search",
                "hud": search.get("hud", ""),
                "detail": (search.get("detail", "")
                           + "\n\n(Search results shown directly; "
                             "no model tier could compose them.)"),
                "provider": "deterministic", "tool": tool_name,
                "source_url": search.get("source_url", ""),
                "error": "", "route": route_name,
                **({"fallback_from": failures} if failures else {})}

    # -- native function-calling loop ----------------------------------------
    def _reason_native(self, text: str, history: list[dict] | None,
                       executor: ToolExecutor, memory_facts: str,
                       memory_save_authorized: bool) -> dict:
        executor.memory_save_authorized = memory_save_authorized
        messages: list[dict] = [{
            "role": "system",
            "content": build_system_prompt(memory_facts=memory_facts),
        }]
        # Context strategy: the last 8 exchanges (16 messages).
        # Older turns are dropped by conversation.py already; the
        # slice here is a second guard so a hand-built history
        # cannot flood the context window on the glasses.
        for turn in (history or [])[-16:]:
            if isinstance(turn, dict) and turn.get("content"):
                messages.append({"role": turn.get("role", "user"),
                                 "content": str(turn["content"])[:1000]})
        messages.append({"role": "user", "content": text})

        last_tool: dict | None = None
        last_kind = "reply"
        last_tool_name = ""
        for _round in range(self.max_iterations):
            try:
                reply = self.provider.chat_with_tools(
                    messages, TOOL_SCHEMAS)
            except Exception as exc:  # transport blew up mid-call
                return self._fail(str(exc), last_tool)
            if not reply.get("found"):
                return self._fail(
                    reply.get("error") or "LLM failed.", last_tool)
            calls = reply.get("tool_calls") or []
            content = (reply.get("content") or "").strip()
            if not calls:
                # A small model may emit the tool call as plain-text
                # JSON instead of structured tool_calls — recover
                # it and execute it, instead of showing raw JSON.
                recovered = _parse_text_tool_call(content)
                if recovered is not None:
                    calls = [recovered]
            if not calls:
                # Direct answer — greeting, empathy, opinion, or
                # something the model knows well enough to say.
                return {"found": True,
                        "kind": self._direct_kind(text, content),
                        "hud": _first_sentence(content) if content else "",
                        "detail": content,
                        "provider": self.provider_name,
                        "tool": last_tool_name,
                        "source_url": "", "error": ""}
            # The model asked for tools. Execute each one (validated),
            # and hand the results back as `tool` role messages.
            messages.append({"role": "assistant", "content": content,
                             "tool_calls": [
                                 {"function": {"name": c["name"],
                                               "arguments": c["arguments"]}}
                                 for c in calls]})
            for call in calls:
                result = executor.execute(call["name"], call["arguments"])
                last_tool = result
                last_tool_name = call["name"]
                last_kind = result.get("kind") or call["name"]
                messages.append({"role": "tool",
                                 "content": tool_result_to_text(result)})
            # Loop: the model now composes from the tool results,
            # or calls another tool if it needs more.
        # Max iterations reached: answer with the last real tool
        # result instead of guessing or looping forever.
        if last_tool is not None:
            return {"found": True, "kind": last_kind,
                    "hud": last_tool.get("hud", ""),
                    "detail": last_tool.get("detail", ""),
                    "provider": self.provider_name,
                    "tool": last_tool.get("kind", ""),
                    "source_url": last_tool.get("source_url", ""),
                    "error": ""}
        return self._fail("LLM kept calling tools without answering.",
                          None)

    def _fail(self, error: str, last_tool: dict | None) -> dict:
        """Honest failure — with a real tool result as the answer
        when one exists (real data beats no answer)."""
        if last_tool is not None and last_tool.get("found"):
            return {"found": True, "kind": last_tool.get("kind", ""),
                    "hud": last_tool.get("hud", ""),
                    "detail": last_tool.get("detail", ""),
                    "provider": self.provider_name,
                    "tool": last_tool.get("kind", ""),
                    "source_url": last_tool.get("source_url", ""),
                    "error": ""}
        return {"found": False, "kind": "", "hud": "",
                "detail": error or "LLM failed.",
                "provider": self.provider_name, "tool": "",
                "source_url": "", "error": error or "LLM failed."}

    # -- legacy v1 text protocol (chat-only providers) -----------------------
    def _reason_legacy(self, text: str, history: list[dict] | None,
                       tools: dict) -> dict:
        """The Phase 5 v1 loop: ``CALL: <tool> <args>`` lines.

        Kept so providers with only ``chat()`` (old test fakes,
        and any future text-only provider) still work. Native
        providers never reach this code.
        """
        messages: list[dict] = [{"role": "system",
                                 "content": build_system_prompt()}]
        for turn in (history or [])[-6:]:
            if isinstance(turn, dict) and turn.get("content"):
                messages.append({"role": turn.get("role", "user"),
                                 "content": str(turn["content"])[:1000]})
        messages.append({"role": "user", "content": text})

        first = self.provider.chat(messages)
        if not first.get("found"):
            return {"found": False, "kind": "", "hud": "",
                    "detail": first.get("detail") or "LLM failed.",
                    "provider": self.provider_name, "tool": "",
                    "source_url": "",
                    "error": first.get("detail") or "LLM failed."}

        reply = first.get("detail") or first.get("answer") or ""
        call = parse_call(reply)
        if call is None:
            return {"found": True, "kind": self._direct_kind(text, reply),
                    "hud": first.get("answer") or reply,
                    "detail": reply,
                    "provider": self.provider_name, "tool": "",
                    "source_url": "", "error": ""}

        tool_name, tool_args = call
        tool = tools.get(tool_name)
        if tool is None:
            return {"found": False, "kind": "", "hud": "",
                    "detail": f"I tried to use a tool I don't have: '{tool_name}'.",
                    "provider": self.provider_name, "tool": tool_name,
                    "source_url": "",
                    "error": f"Unknown tool '{tool_name}'."}
        try:
            result = tool(tool_args)
        except Exception as exc:
            return {"found": False, "kind": "", "hud": "",
                    "detail": f"The {tool_name} tool failed: {exc}.",
                    "provider": self.provider_name, "tool": tool_name,
                    "source_url": "", "error": str(exc)}
        tool_detail = (result or {}).get("detail") or ""
        tool_hud = (result or {}).get("hud") or tool_detail
        kind = (result or {}).get("kind") or "reply"
        follow_up = list(messages) + [
            {"role": "assistant", "content": reply},
            {"role": "user",
             "content": f"Short answer for the lens: {tool_hud}\n"
                        f"Tool result ({tool_name}): {tool_detail}\n\n"
                        "Now answer the user briefly (1-2 short "
                        "sentences for the lens, starting from the "
                        "short answer above) and then with a little "
                        "more detail. Answer in the user's language."},
        ]
        second = self.provider.chat(follow_up)
        if second.get("found"):
            detail = second.get("detail") or second.get("answer") or ""
            return {"found": True, "kind": kind,
                    "hud": second.get("answer") or tool_hud,
                    "detail": detail,
                    "provider": self.provider_name, "tool": tool_name,
                    "source_url": (result or {}).get("source_url", ""),
                    "error": ""}
        return {"found": True, "kind": kind, "hud": tool_hud,
                "detail": tool_detail,
                "provider": self.provider_name, "tool": tool_name,
                "source_url": (result or {}).get("source_url", ""),
                "error": ""}

    # -- direct-answer labelling ----------------------------------------------
    @staticmethod
    def _direct_kind(text: str, content: str = "") -> str:
        """Card label for a direct (no-tool) answer — display only,
        never routing. Empathy when the user expresses a feeling,
        greeting when they greet, otherwise a plain reply."""
        try:
            from empathy import detect_feelings, sentiment_score
            sent = sentiment_score(text)
            if sent["label"] == "negative" and detect_feelings(text):
                return "empathy"
        except Exception:
            pass
        try:
            from persona import greet
            if greet(text, None)["handled"]:
                return "greeting"
        except Exception:
            pass
        try:
            from spell import levenshtein
            toks = [w.strip("?,!.") for w in text.lower().split()]
            toks = [w for w in toks if levenshtein(w, "salvino") > 2]
            if " ".join(toks) in {"hola", "hi", "hello", "hey",
                                  "buenos dias", "buenas tardes",
                                  "buenas noches", "buenas", "que tal",
                                  "good morning", "good evening",
                                  "good afternoon"}:
                return "greeting"
        except Exception:
            pass
        lang = detect_language(text)
        words = set(text.lower().split())
        if lang == "es" and words & {"funciones", "puedes", "hacer"}:
            return "capabilities"
        if words & {"functions", "capabilities"}:
            return "capabilities"
        return "reply"


def _first_sentence(text: str) -> str:
    """First sentence of *text* — the HUD shows one short line."""
    import re as _re
    text = " ".join((text or "").split())
    m = _re.search(r"\.\s", text)
    return text[: m.start() + 1] if m else text


def _executor_to_legacy_dict(executor: ToolExecutor) -> dict:
    """Wrap an executor's handlers as legacy string-arg tools.

    Only for ``chat()``-only providers: the legacy ``CALL:``
    protocol passes one string, so each handler is called with
    the natural single argument for its tool (topic, expression,
    fact, text). Date/time tools are computed by the executor
    itself and are not in the legacy dict — the legacy path's
    ``date`` tool is the agent's own ``_brain_tools`` date
    function when the caller passes the old dict.
    """
    _ARG_KEY = {"ask_wikipedia": "topic", "get_formula": "topic",
                "web_search": "query",
                "calculate_math": "expression", "save_memory": "fact",
                "translate": "text", "get_memory": "key",
                "recall_memory": "query",
                "get_capabilities": "language"}
    out: dict = {}
    for name, handler in executor.handlers.items():
        if name not in _ARG_KEY:
            continue

        def _make(handler=handler, key=_ARG_KEY[name]):
            def _call(text: str) -> dict:
                return handler({key: text} if text else {})
            return _call
        out[name] = _make()
    # Legacy aliases: the v1 text protocol used short names
    # ("CALL: formula …"), so a chat-only provider's script
    # still finds its tool.
    for _native, _legacy in (
            ("ask_wikipedia", "wikipedia"), ("get_formula", "formula"),
            ("web_search", "search"),
            ("calculate_math", "math"), ("save_memory", "remember"),
            ("get_capabilities", "capabilities")):
        if _native in out:
            out[_legacy] = out[_native]
    # Date/time are computed inside the executor itself, so they
    # have no handler in ``executor.handlers`` — wire them here
    # from the validated tools, with the legacy string argument
    # ("tomorrow", "yesterday", "") mapped to a day shift.
    from language import date_shift as _day_shift

    def _legacy_date(text: str) -> dict:
        shift = _day_shift(text or "")
        return executor.execute(
            "date_shift",
            {"unit": "days", "amount": shift if shift is not None else 0})

    def _legacy_time(_text: str) -> dict:
        return executor.execute("get_datetime", {})

    out["date"] = _legacy_date
    out["time"] = _legacy_time
    return out


def _dict_tools_to_executor(tools: dict,
                            memory_save_authorized: bool) -> ToolExecutor:
    """Wrap legacy string-callable tools as a ToolExecutor.

    Used when a native provider is configured but the caller
    handed over the old dict: each legacy tool becomes a handler
    that receives its string argument. Native schemas still
    validate the call first — a model calling ``date_shift``
    with a string argument would fail validation, so legacy
    dicts only work for the string-argument tools (wikipedia,
    formula, math, translate, date, time, capabilities,
    remember, photo). The agent's own executor (built from
    real handlers) is the real path; this is a compatibility
    shim, not the design.
    """
    handlers: dict = {}

    def _wrap(name):
        def _call(args: dict) -> dict:
            fn = tools.get(name)
            if fn is None:
                return {"found": False, "kind": "tool_error",
                        "hud": f"I tried to use a tool I don't have: '{name}'.",
                        "detail": f"Unknown tool '{name}'.",
                        "source_url": ""}
            raw = args.get("topic") or args.get("expression") \
                or args.get("text") or args.get("fact") \
                or args.get("query") or args.get("args") or ""
            if name == "translate":
                raw = f"{args.get('text', '')} to {args.get('target_language', '')}"
            if name in ("get_datetime", "get_capabilities"):
                raw = args.get("language", "")
            if name == "date_shift":
                raw = str(args.get("amount", "")) + " " + args.get("unit", "")
            try:
                result = fn(raw)
            except Exception as exc:
                return {"found": False, "kind": "tool_error",
                        "hud": f"The {name} tool failed.",
                        "detail": f"The {name} tool failed: {exc}.",
                        "source_url": ""}
            return result if isinstance(result, dict) else {
                "found": True, "kind": name, "hud": str(result),
                "detail": str(result), "source_url": ""}
        return _call

    for _name in ("wikipedia", "formula", "search", "web_search", "math",
                  "translate", "date", "time", "capabilities", "remember",
                  "photo"):
        if _name in tools:
            # Map legacy names to the native schema names.
            _native = {"wikipedia": "ask_wikipedia",
                       "formula": "get_formula",
                       "search": "web_search",
                       "math": "calculate_math",
                       "translate": "translate", "date": "date_shift",
                       "time": "get_datetime",
                       "capabilities": "get_capabilities",
                       "remember": "save_memory",
                       "photo": "take_photo"}.get(_name, _name)
            if _native in ("ask_wikipedia", "get_formula",
                           "calculate_math", "translate",
                           "get_capabilities", "save_memory",
                           "web_search"):
                handlers[_native] = _wrap(_name)
    # get_datetime / date_shift are computed inside the executor.
    return ToolExecutor(handlers=handlers,
                        memory_save_authorized=memory_save_authorized)
