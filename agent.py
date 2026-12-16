"""Phase 1 smart-glasses agent — main loop (CLI simulation).

Run:  python agent.py

What changed in Phase 1 (vs Phase 0 stubs):
- ``ask`` is REAL: Wikipedia REST API by default (stdlib urllib,
  no key), or an OpenAI-compatible LLM when ``OPENAI_API_KEY`` /
  ``LLM_API_KEY`` is set — see ``llm.py``. No answer is ever
  invented: no Wikipedia page means an honest "not found".
- ``translate`` is REAL: MyMemory free API — see ``translate.py``.
  Quota exhaustion and network errors are reported, never faked.
- ``look <image path>`` is REAL basic analysis: format, pixel
  size, file size, dominant colours (Pillow) — see ``vision.py``.
  Still no VLM: objects/text are NOT claimed.
- ``listen`` is REAL voice input when Whisper or
  SpeechRecognition is installed — see ``voice.py``. With neither
  installed it says so and falls back to typed input.

HUD discipline (Phase 1): long answers stay OUT of the 3x40 card.
The card shows a short summary; the full answer prints below it
as a DETAIL block (``hud.render_response_with_detail``).

Architecture::

    typed input / mic -> dispatcher.parse_command()
                      -> Agent.handle()  (this file)
                      -> llm / translate / vision / camera / voice
                      -> HUD card (+ DETAIL) printed to the terminal

Concepts for David:
- *Pluggable providers*: ``ask``/``translate``/``look`` each take
  a provider object with a fixed return shape. Swapping Wikipedia
  for a real LLM, or MyMemory for another translator, means
  swapping one object — ``agent.py`` does not change.
- *Split compute*: heavy thinking (LLM, VLM, translation) is a
  separate module behind an interface — on real glasses that
  module runs on the paired phone / cloud, not in the frames.
- *Honest failure*: every provider returns ``found``/``error``
  flags. The agent shows the failure instead of inventing an
  answer — a fake confident answer on your face is worse than
  "not connected yet".
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timedelta

import voice
from brain import ReasoningBrain
from capabilities import capabilities_text
from camera import Camera
from config import (
    AGENT_NAME,
    BATTERY_DRAIN_PER_CAPTURE,
    SIMULATED_BATTERY_PERCENT,
    WAKE_WORD,
)
from conversation import ConversationMemory
from dispatcher import KNOWN_COMMANDS, ParsedCommand, parse_command, parse_translate_args
from formulas import extract_formula_topic, lookup_formula
from hud import render_card, render_error, render_response, render_response_with_detail
from empathy import compose_empathy
from language import (
    date_shift,
    detect_language,
    format_date,
    format_relative_date,
    format_time,
    is_date_question,
    is_date_time_question,
    is_exit_text,
    is_time_question,
    now_bogota,
)
from learning import MissedLog, parse_teach, teach as teach_intent
from llm import WikipediaProvider, ask_question, ask_with_reasoning
from reasoning import CONFIDENCE_THRESHOLD, IntentClassifier
from math_solver import is_math_input, looks_like_question, solve_math
from memory import PersonalMemory, extractive_summary
from persona import greet, respond_personal
from phone_client import PhoneClient
from spell import correct_command, correct_text
from tools import ToolExecutor
from translate import translate_text
from vision import describe_scene, format_scene_for_hud
from web_search import search_web


def _explicit_memory_request(text: str) -> bool:
    """True only when the user EXPLICITLY asked to remember
    something — "recuerda que…", "remember that…", "remember
    this", "guarda que…". Anything else (including a fact the
    LLM merely inferred, like "I like jazz" in passing) is NOT
    authorisation: the brain must ask first. This is the gate
    that ``tools.ToolExecutor`` enforces — it lives in the
    program, not in the model's prompt, so no wording can
    bypass it.
    """
    low = (text or "").lower()
    return bool(re.search(
        r"\b(recuerda que|recuerda esto|guarda que|acuérdate de que|"
        r"acuerdate de que|remember that|remember this|"
        r"please remember|recuerdalo|remember it)\b", low))

HELP_TEXT = (
    "help | look <desc/path> | photo | record | "
    "ask <q> | translate <text> to <lang> | listen"
)
# HUD cards hold at most 3 lines, so the help list must fit in 3
# compressed lines — a 6-line list would be silently cut off.
HELP_LINES = [
    "help | look <desc> | photo",
    "record | ask <q> | math | translate",
    "memory | forget | listen | teach",
]


def _bibliography_detail(result: dict) -> str:
    """DETAIL block for an ask answer: Answer, Why, Sources.

    All sources are real URLs from the provider (Wikipedia API) —
    never invented. Falls back to the single source_url when the
    provider predates the ``sources`` list (old test fakes).
    """
    detail = result.get("detail") or ""
    sentences = re.split(r"(?<=[.!?])\s+", detail.strip())
    why = sentences[1] if len(sentences) > 1 else (
        "See the sources below for the full explanation.")
    sources = result.get("sources") or []
    if not sources and result.get("source_url"):
        sources = [{"title": result.get("source", "Source"),
                    "url": result["source_url"]}]
    lines = [f"Answer: {result.get('answer') or detail}",
             f"Why: {why}", "", "Sources:"]
    for i, src in enumerate(sources, 1):
        lines.append(f"{i}. {src.get('title', '')} — {src.get('url', '')}")
    return "\n".join(lines)


def _last_math_expression(text: str) -> str:
    """Strip command words so follow-ups reuse the expression only."""
    t = re.sub(r"^(what is|calculate|compute|solve|calc)\s+", "",
               text.strip(), flags=re.I)
    t = re.sub(r"^(derivative of|integral of)\s+", "", t, flags=re.I)
    return t.strip()


def parse_translate_full(args: str) -> tuple[str, str, str] | None:
    """Parse ``<text> to <lang>`` or ``<text> from <src> to <lang>``.

    Returns ``(text, lang, source_lang)`` or None. The ``from``
    form exists because MyMemory needs an explicit source language
    (``auto`` is rejected): ``translate hola from spanish to
    english``.
    """
    lower = args.lower()
    from_idx = lower.rfind(" from ")
    to_idx = lower.rfind(" to ")
    if to_idx == -1:
        return None
    if from_idx != -1 and from_idx < to_idx:
        text = args[:from_idx].strip()
        src = args[from_idx + len(" from "):to_idx].strip()
        lang = args[to_idx + len(" to "):].strip()
        if text and src and lang:
            return text, lang, src
    parsed = parse_translate_args(args)
    if parsed is None:
        return None
    text, lang = parsed
    return text, lang, "en"


class Agent:
    """The glasses agent. Owns state; commands return HUD text."""

    def __init__(self, camera: Camera | None = None,
                 llm_provider=None, urlopen=None,
                 voice_recognizer=None, memory_path=None,
                 conversation_path=None, classifier=None,
                 missed_path=None, brain=None,
                 memory_db_path=None, embedder=None) -> None:
        self.name = AGENT_NAME
        self.camera = camera or Camera()
        self.battery = SIMULATED_BATTERY_PERCENT
        self.last_scene: dict | None = None
        # Injected for tests: a fake LLM provider, a fake urlopen,
        # or a fake mic recognizer. None = real behaviour.
        self.llm_provider = llm_provider
        self._urlopen = urlopen
        self.voice_recognizer = voice_recognizer
        # Phase 1.5: personal memory + conversation memory.
        # memory_path lets tests use a temp file instead of the real one.
        # Phase 9: profile + episodes in SQLite (data/salvino.db
        # beside memory.json); tests inject tmp paths + a fake
        # embedder so recall is hermetic.
        self.memory = PersonalMemory(
            memory_path, db_path=memory_db_path, embedder=embedder)
        # This session's exchanges, for the episode saved on
        # exit / `save today` (Phase 9). Separate from the
        # persisted last-8 conversation window.
        self.session_exchanges: list[dict] = []
        self._pending_forget: str | None = None
        # Phase 2: conversation memory (last 6 exchanges, persisted)
        # and the phone split-compute client (local stub in Phase 2).
        self.conversation = (ConversationMemory(conversation_path)
                             if conversation_path else ConversationMemory())
        self.phone = PhoneClient()
        # Phase 3: the reasoning brain (trained intent classifier)
        # and the learn-from-misses log. Tests inject a classifier
        # trained on a temp intents file and a temp missed log.
        self.classifier = classifier or IntentClassifier()
        self.missed = MissedLog(missed_path) if missed_path else MissedLog()
        # Phase 5: the LLM-first brain. Tests inject a fake brain;
        # None means "pick one from the environment" (Ollama /
        # Gemini / OpenAI key) — and with nothing configured the
        # brain reports unavailable and the classifier below is
        # the fallback. The brain is NOT fed by llm_provider:
        # that fake is the ask pipeline's Wikipedia stand-in.
        self.brain = brain if brain is not None else ReasoningBrain()
        self.last_topic: str | None = None
        self.last_math_expr: str | None = None

    # -- helpers ------------------------------------------------------------
    def _drain_battery(self) -> None:
        self.battery = max(0, self.battery - BATTERY_DRAIN_PER_CAPTURE)

    def _record_exchange(self, question: str, answer: str) -> None:
        """Conversation window + this session's episode material."""
        self.conversation.record(question, answer)
        self.session_exchanges.append(
            {"user": str(question)[:500],
             "assistant": str(answer)[:500]})

    def save_today_episode(self) -> dict | None:
        """Summarize this session into one episode (Phase 9).

        The daily tier (Gemini/local — never Nemotron: the
        summary contains personal conversation) writes it when
        available; otherwise the deterministic extractive
        fallback lists the topics. Either way the episode is
        visible via `memory` and deletable via `forget`.
        Returns the stored episode, or None when there is
        nothing to save.
        """
        if not self.session_exchanges:
            return None
        summary = ""
        providers = getattr(self.brain, "providers", {}) or {}
        for tier in ("gemini", "ollama", "env"):
            provider = providers.get(tier)
            if provider is None or not hasattr(provider, "chat"):
                continue
            transcript = "\n".join(
                f"David: {ex['user']}\nSalvino: {ex['assistant']}"
                for ex in self.session_exchanges[-12:])
            try:
                reply = provider.chat([
                    {"role": "system",
                     "content": "Summarize this session between "
                                "David and his assistant Salvino "
                                "in 1-2 sentences for a daily "
                                "memory log: what was discussed, "
                                "decided, or learned. Facts only, "
                                "no invention."},
                    {"role": "user", "content": transcript}])
            except Exception:
                reply = {}
            text = (reply.get("detail")
                    or reply.get("content") or "").strip()
            if reply.get("found") and text:
                summary = " ".join(text.split())[:600]
                break
        if not summary:
            summary = extractive_summary(self.session_exchanges)
        if not summary:
            return None
        episode = self.memory.add_episode(summary)
        if episode is not None:
            self.session_exchanges = []
        return episode

    def _forget_command(self, args: str) -> str:
        """`forget <text>` — preview, confirm, then delete.

        Deletion is David's explicit command, never a model
        tool. First call lists exactly what matches; only
        `forget confirm` deletes it. `forget cancel` backs out.
        """
        text = (args or "").strip()
        if text.lower() == "confirm" and self._pending_forget:
            deleted = self.memory.forget(self._pending_forget)
            self._pending_forget = None
            lines = [f"- profile: {f['key']} = {f['value']}"
                     for f in deleted["profile"]]
            lines += [f"- episode [{e['date']}]: {e['summary']}"
                      for e in deleted["episodes"]]
            return render_response_with_detail(
                self.name, "Memory", "Forgotten.",
                "Deleted:\n" + ("\n".join(lines) or "- (nothing)"))
        if text.lower() in ("cancel", "confirm", "", "it", "that",
                            "esto", "eso"):
            self._pending_forget = None
            return render_response_with_detail(
                self.name, "Memory", "Forget what?",
                "Use: forget <text> — I will list what matches "
                "and ask you to confirm before deleting.")
        preview = self.memory.preview_forget(text)
        if not preview["profile"] and not preview["episodes"]:
            self._pending_forget = None
            return render_response_with_detail(
                self.name, "Memory", "Nothing matches that.",
                f"No profile fact or episode matches {text!r} — "
                "nothing was deleted.")
        self._pending_forget = text
        lines = [f"- profile: {f['key']} = {f['value']}"
                 for f in preview["profile"]]
        lines += [f"- episode [{e['date']}]: {e['summary']}"
                  for e in preview["episodes"]]
        return render_response_with_detail(
            self.name, "Memory", "Delete these memories?",
            "This matches:\n" + "\n".join(lines)
            + "\n\nType 'forget confirm' to delete, or "
              "'forget cancel' to keep them.")

    def _ask_pipeline(self, question: str) -> tuple[str, bool]:
        """Shared ask path for `ask ...` and bare questions."""
        self.last_topic = question
        # Phase 2: LLM brain gets the last exchanges as context;
        # the exchange is recorded so follow-ups work. When no
        # LLM key is set, ask_question falls back to Wikipedia
        # exactly as in Phase 1.5.
        if self.llm_provider is not None:
            # Tests inject a fake provider; use the old path.
            result = ask_question(
                question, provider=self.llm_provider,
                history=self.conversation.history())
        else:
            # Phase 3: the LLM (Ollama / OpenAI key) reasons over
            # the question with Wikipedia as a tool; with no LLM
            # configured this is exactly the Wikipedia path.
            result = ask_with_reasoning(
                question, history=self.conversation.history(),
                urlopen=self._urlopen)
        if result["found"] and result["answer"]:
            self._record_exchange(question, result["answer"])
            detail = _bibliography_detail(result)
            return render_response_with_detail(
                self.name, "Ask", result["answer"], detail,
                result["source_url"],
            ), False
        # Honest failure: no page / no key / network down.
        # Phase 6: no more dead-ends — while a brain is
        # configured, it gets the question: it can answer from
        # its own knowledge or research the web before Salvino
        # admits it doesn't know.
        brain_out = self._brain_pipeline(question)
        if brain_out is not None:
            return brain_out
        return render_response_with_detail(
            self.name, "Ask",
            "I don't know that yet.",
            result["detail"] or result["error"],
            result["source_url"],
        ), False

    def _formula_result(self, topic: str, wiki_provider=None) -> dict:
        """Formula lookup as data (not rendered text), for the
        formula pipeline AND the brain's formula tool.

        DB first, Wikipedia for the topic alone when the DB misses.
        Returns {"found", "kind", "hud", "detail", "source_url"} —
        "found" False still carries an honest HUD/detail, because
        "I don't know that formula" is a real answer.
        """
        self.last_topic = f"formula for {topic}"
        entry = lookup_formula(topic)
        if entry["found"]:
            detail = (f"{entry['name']}\n{entry['variables']}\n\n"
                      f"Source: {entry['source']}")
            return {"found": True, "kind": "formula",
                    "hud": entry["formula"], "detail": detail,
                    "source_url": entry["source_url"]}
        # Not in the DB: ask Wikipedia for the topic alone.
        result = ask_question(topic, provider=wiki_provider,
                              history=self.conversation.history())
        if result["found"] and result["answer"]:
            self._record_exchange(f"formula for {topic}", result["answer"])
            return {"found": True, "kind": "formula",
                    "hud": result["answer"],
                    "detail": _bibliography_detail(result),
                    "source_url": result["source_url"]}
        detail = (result["detail"] or result["error"]
                  or f"No formula found for '{topic}'.")
        return {"found": False, "kind": "formula",
                "hud": "I don't know that formula yet.",
                "detail": detail, "source_url": result["source_url"]}

    def _formula_pipeline(self, topic: str) -> tuple[str, bool]:
        """'What is the formula for X?' — DB first, Wikipedia for X alone.

        Phase 2 fix for David's log: searching Wikipedia for the
        whole phrase "the formula for velocity" finds no page, so
        the topic alone is what gets searched.

        Phase 6: no more dead-ends. When the DB and Wikipedia both
        miss, the question goes to the LLM brain while one is
        configured — it can answer from its own knowledge or
        research the web — instead of "I don't know that formula
        yet". Only with no usable brain at all is the dead-end
        honest, and it says exactly what was searched.
        """
        result = self._formula_result(topic,
                                      wiki_provider=self.llm_provider)
        if result["found"]:
            return render_response_with_detail(
                self.name, "Formula", result["hud"], result["detail"],
                result["source_url"],
            ), False
        brain_out = self._brain_pipeline(
            f"what is the formula of {topic}?")
        if brain_out is not None:
            return brain_out
        if self.brain.available():
            searched = ("I checked the formula database and "
                        "Wikipedia, and the LLM brain could not "
                        "answer either.")
        else:
            searched = ("I checked the formula database and "
                        "Wikipedia, and no LLM brain is configured "
                        "to research further — start Ollama "
                        "(ollama serve) and ask again.")
        return render_response_with_detail(
            self.name, "Formula", result["hud"],
            f"{result['detail']}\n\n{searched}",
            result["source_url"],
        ), False

    def _math_pipeline(self, text: str) -> tuple[str, bool]:
        """Shared maths path for `solve ...` and bare maths."""
        result = solve_math(text)
        if result["found"] and result["answer"]:
            # Remember the expression for follow-ups ("and its derivative?").
            self.last_math_expr = _last_math_expression(text)
            return render_response_with_detail(
                self.name, "Math", result["answer"], result["detail"],
            ), False
        return render_response_with_detail(
            self.name, "Math", "Couldn't solve that.",
            result["detail"] or result["error"],
        ), False

    def _date_result_for_shift(self, shift: int, lang: str,
                               now=None) -> dict:
        """Date as data for a day offset from today (0 = today,
        1 = tomorrow, -1 = yesterday, 2 = day after tomorrow).

        Phase 5: the offset is a *computation* from a real
        datetime — the LLM's date tool and the no-LLM date
        pipeline both use it, and the LLM decides which day the
        user meant. Nothing here matches a phrase.
        """
        now = now or now_bogota()
        target = now + timedelta(days=shift)
        date_str = format_relative_date(target, lang, shift)
        return {"found": True, "kind": "date", "hud": date_str,
                "detail": f"{date_str}\n{format_time(now, lang)}",
                "source_url": ""}

    def _date_time_pipeline(self, text: str) -> tuple[str, bool]:
        """Date / time questions, in the user's language — Phase 4,
        relative days in Phase 5.

        "que dia es hoy?" -> "Hoy es lunes 16 de noviembre de
        2026" (real date, Bogota time, Spanish weekday/month
        names). "que dia es mañana?" -> tomorrow's date, computed
        as today + 1 day. "que hora es?" -> "Son las 09:05".
        English gets the English equivalent. The date is never
        invented: it comes from datetime.now() in America/Bogota.
        """
        lang = detect_language(text)
        now = now_bogota()
        wants_date = is_date_question(text)
        wants_time = is_time_question(text)
        if wants_time and not wants_date:
            return render_response(
                self.name, "Time", format_time(now, lang)), False
        if wants_date and not wants_time:
            shift = date_shift(text)
            result = self._date_result_for_shift(
                shift if shift is not None else 0, lang, now)
            return render_response_with_detail(
                self.name, "Date", result["hud"], result["detail"]), False
        detail = f"{format_date(now, lang)}\n{format_time(now, lang)}"
        return render_response_with_detail(
            self.name, "Time",
            f"{format_date(now, lang)} — {format_time(now, lang)}",
            detail), False

    # -- Phase 5: the LLM brain's tools --------------------------------------
    def _brain_tools(self, plain: str) -> dict:
        """Callables the brain may invoke, wired to the real tools.

        Each takes one string arg and returns {"found", "kind",
        "hud", "detail", "source_url"}. Wikipedia here is always
        the real Wikipedia provider — the LLM is the reasoner, so
        the fact tool must not call the LLM again.
        """
        lang = detect_language(plain)
        wiki = WikipediaProvider(urlopen=self._urlopen)

        def _wikipedia(topic: str) -> dict:
            result = wiki.ask(topic)
            if result["found"] and result["answer"]:
                return {"found": True, "kind": "ask",
                        "hud": result["answer"],
                        "detail": _bibliography_detail(result),
                        "source_url": result["source_url"]}
            return {"found": False, "kind": "ask",
                    "hud": "I don't know that yet.",
                    "detail": result["detail"] or result["error"],
                    "source_url": ""}

        def _formula(topic: str) -> dict:
            return self._formula_result(topic, wiki_provider=wiki)

        def _web_search(text: str) -> dict:
            return search_web(text, urlopen=self._urlopen)

        def _math(expr: str) -> dict:
            result = solve_math(expr)
            if result["found"] and result["answer"]:
                self.last_math_expr = _last_math_expression(expr)
                return {"found": True, "kind": "math",
                        "hud": result["answer"],
                        "detail": result["detail"], "source_url": ""}
            return {"found": False, "kind": "math",
                    "hud": "Couldn't solve that.",
                    "detail": result["detail"] or result["error"],
                    "source_url": ""}

        def _translate(args: str) -> dict:
            parsed_args = parse_translate_full(args)
            if parsed_args is None:
                return {"found": False, "kind": "translate",
                        "hud": "Translation failed.",
                        "detail": "Use: translate <text> to <lang>",
                        "source_url": ""}
            text, target, src = parsed_args
            result = translate_text(text, target, source_lang=src,
                                    urlopen=self._urlopen)
            if result["translated"]:
                return {"found": True, "kind": "translate",
                        "hud": f"'{result['original']}' -> "
                               f"{result['translated']}",
                        "detail": f"{result['original']} "
                                  f"({result['source_lang']}) -> "
                                  f"{result['translated']} ({target}) "
                                  f"via {result['source']}.",
                        "source_url": ""}
            return {"found": False, "kind": "translate",
                    "hud": "Translation failed.",
                    "detail": result["error"], "source_url": ""}

        _DATE_SHIFTS = {"today": 0, "hoy": 0, "tomorrow": 1,
                        "manana": 1, "mañana": 1, "yesterday": -1,
                        "ayer": -1, "day after tomorrow": 2,
                        "pasado manana": 2, "pasado mañana": 2, "": 0}

        def _date(args: str) -> dict:
            shift = _DATE_SHIFTS.get(args.strip().lower(), 0)
            return self._date_result_for_shift(shift, lang)

        def _time(_args: str) -> dict:
            now = now_bogota()
            return {"found": True, "kind": "time",
                    "hud": format_time(now, lang),
                    "detail": f"{format_date(now, lang)}\n"
                              f"{format_time(now, lang)}",
                    "source_url": ""}

        def _capabilities(_args: str) -> dict:
            res = capabilities_text(lang)
            return {"found": True, "kind": res["kind"],
                    "hud": res["hud"], "detail": res["detail"],
                    "source_url": ""}

        def _remember(fact: str) -> dict:
            stored = self.memory.remember(fact)
            return {"found": True, "kind": "memory",
                    "hud": "Noted. I'll remember that.",
                    "detail": f"Stored: {stored['text']}\n"
                              f"Key: {stored['key']} = {stored['value']}",
                    "source_url": ""}

        def _photo(_args: str) -> dict:
            record = self.camera.take_photo()
            self._drain_battery()
            return {"found": True, "kind": "photo",
                    "hud": f"Saved {record['filename']}",
                    "detail": f"Saved {record['filename']}",
                    "source_url": ""}

        return {"wikipedia": _wikipedia, "formula": _formula,
                "web_search": _web_search,
                "math": _math, "translate": _translate, "date": _date,
                "time": _time, "capabilities": _capabilities,
                "remember": _remember, "photo": _photo}

    # -- Phase 5 v2: the native function-calling executor --------------
    def _brain_executor(self, plain: str) -> ToolExecutor:
        """The tool executor for the native brain: same real tools
        as ``_brain_tools``, but as validated, schema-bound
        handlers (``tools.ToolExecutor``).

        Separation: the brain reasons, this executor executes.
        Date/time tools are computed inside the executor itself
        (``tools.py``); photo/record are NOT here — the model
        cannot take a photo or record, those stay explicit
        program commands. ``save_memory`` is gated on
        ``_explicit_memory_request`` in ``_brain_pipeline``.
        """
        lang = detect_language(plain)
        wiki = WikipediaProvider(urlopen=self._urlopen)

        def _wikipedia(args: dict) -> dict:
            result = wiki.ask(args.get("topic", ""),
                              language=args.get("language") or lang)
            if result["found"] and result["answer"]:
                return {"found": True, "kind": "ask",
                        "hud": result["answer"],
                        "detail": _bibliography_detail(result),
                        "source_url": result["source_url"]}
            return {"found": False, "kind": "ask",
                    "hud": "I don't know that yet.",
                    "detail": result["detail"] or result["error"],
                    "source_url": ""}

        def _formula(args: dict) -> dict:
            return self._formula_result(args.get("topic", ""),
                                        wiki_provider=wiki)

        def _web_search(args: dict) -> dict:
            """Free, keyless web research (Bing HTML, Phase 8.3).
            Read-only search — results are text for the model to
            compose from, never code, never a tool call."""
            return search_web(args.get("query", ""),
                              max_results=args.get("max_results", 5),
                              urlopen=self._urlopen)

        def _math(args: dict) -> dict:
            result = solve_math(args.get("expression", ""))
            if result["found"] and result["answer"]:
                self.last_math_expr = _last_math_expression(
                    args.get("expression", ""))
                return {"found": True, "kind": "math",
                        "hud": result["answer"],
                        "detail": result["detail"], "source_url": ""}
            return {"found": False, "kind": "math",
                    "hud": "Couldn't solve that.",
                    "detail": result["detail"] or result["error"],
                    "source_url": ""}

        def _translate(args: dict) -> dict:
            text = args.get("text", "")
            target = args.get("target_language", "")
            src = args.get("source_language") or (
                "es" if detect_language(text) == "es" else "en")
            result = translate_text(text, target, source_lang=src,
                                    urlopen=self._urlopen)
            if result["translated"]:
                return {"found": True, "kind": "translate",
                        "hud": f"'{result['original']}' -> "
                               f"{result['translated']}",
                        "detail": f"{result['original']} "
                                  f"({result['source_lang']}) -> "
                                  f"{result['translated']} ({target}) "
                                  f"via {result['source']}.",
                        "source_url": ""}
            return {"found": False, "kind": "translate",
                    "hud": "Translation failed.",
                    "detail": result["error"], "source_url": ""}

        def _capabilities(args: dict) -> dict:
            res = capabilities_text(args.get("language") or lang)
            return {"found": True, "kind": res["kind"],
                    "hud": res["hud"], "detail": res["detail"],
                    "source_url": ""}

        def _get_memory(args: dict) -> dict:
            key = args.get("key")
            if key:
                value = self.memory.get(key)
                if value is None:
                    return {"found": False, "kind": "memory",
                            "hud": f"I don't know your {key} yet.",
                            "detail": f"No fact stored under '{key}'.",
                            "source_url": ""}
                return {"found": True, "kind": "memory",
                        "hud": f"{key}: {value}",
                        "detail": f"{key}: {value}", "source_url": ""}
            return {"found": True, "kind": "memory",
                    "hud": "Here's what I remember about you.",
                    "detail": self.memory.summary(), "source_url": ""}

        def _recall_memory(args: dict) -> dict:
            found = self.memory.recall(args.get("query", ""))
            if not found["results"]:
                return {"found": False, "kind": "memory",
                        "hud": "I don't remember that.",
                        "detail": "No episode in my memory matches "
                                  "that. Say you do not remember "
                                  "it — do not invent a past.",
                        "source_url": ""}
            lines = [f"- [{r['date']}] {r['summary']}"
                     for r in found["results"]]
            return {"found": True, "kind": "memory",
                    "hud": found["results"][0]["summary"],
                    "detail": (f"Recalled by {found['method']} "
                               "search of past episodes:\n"
                               + "\n".join(lines)),
                    "source_url": ""}

        def _save_memory(args: dict) -> dict:
            stored = self.memory.remember(args.get("fact", ""))
            return {"found": True, "kind": "memory",
                    "hud": "Noted. I'll remember that.",
                    "detail": f"Stored: {stored['text']}\n"
                              f"Key: {stored['key']} = {stored['value']}",
                    "source_url": ""}

        return ToolExecutor(
            handlers={"ask_wikipedia": _wikipedia,
                      "get_formula": _formula,
                      "web_search": _web_search,
                      "calculate_math": _math,
                      "translate": _translate,
                      "get_capabilities": _capabilities,
                      "get_memory": _get_memory,
                      "recall_memory": _recall_memory,
                      "save_memory": _save_memory},
            language=lang,
            memory_save_authorized=_explicit_memory_request(plain))

    def _brain_pipeline(self, plain: str) -> tuple[str, bool] | None:
        """LLM-first reasoning for natural-language input.

        Phase 5 v2: native function calling. The brain gets the
        executor (validated tools), the conversation history (last
        8 exchanges), the personal memory facts, and the
        memory-save authorisation flag. Returns None when no LLM
        is configured or the brain failed — the caller then falls
        back to the local classifier (Phase 3) instead of guessing.
        When the brain answers, the reply is labelled with which
        LLM reasoned, so David always knows which brain he is
        talking to.
        """
        if not self.brain.available():
            return None
        result = self.brain.reason(
            plain, history=self.conversation.history(),
            tools=self._brain_executor(plain),
            # Phase 9: profile + episodes recalled for THIS
            # question. Brain enforces where it may go:
            # personal/daily only, never hard/Nemotron, and
            # stripped for current/knowledge composition.
            memory_facts=self.memory.context_for(plain),
            memory_save_authorized=_explicit_memory_request(plain))
        if not result.get("found"):
            return None
        self._record_exchange(plain, result["detail"])
        if result["provider"] == "deterministic":
            label = "deterministic routing — no model decided this"
        else:
            label = f"Reasoned by {result['provider']} — the LLM brain"
        detail = result["detail"] + f"\n\n({label}.)"
        return render_response_with_detail(
            self.name, result["kind"].title(), result["hud"], detail,
            result.get("source_url") or "",
        ), False

    # -- Phase 3 helpers ------------------------------------------------------
    @staticmethod
    def _trace(result: dict) -> str:
        """Reasoning trace for DETAIL: what Salvino understood and why.

        Shown so David can see the brain work — "Understood as
        empathy_distress (confidence 0.82) because words: feeling,
        bad matched. Sentiment: negative." A black box that guesses
        is worse than one that shows its work.
        """
        words = ", ".join(result.get("matched_words") or ["—"])
        return (f"Understood as {result.get('intent')} "
                f"(confidence {result.get('confidence')}) because "
                f"words: {words} matched. "
                f"Sentiment: {result.get('sentiment')}.")

    def _translate_pipeline(self, args: str) -> tuple[str, bool]:
        """Shared translate path (explicit command + intent routing)."""
        parsed_args = parse_translate_full(args)
        if parsed_args is None:
            return render_error(
                self.name, "Use: translate <text> to <lang>"
            ), False
        text, lang, src = parsed_args
        result = translate_text(text, lang, source_lang=src,
                                urlopen=self._urlopen)
        if result["translated"]:
            return render_response_with_detail(
                self.name, "Translate",
                f"'{result['original']}' -> {result['translated']}",
                f"{result['original']} ({result['source_lang']}) -> "
                f"{result['translated']} ({lang}) via {result['source']}.",
            ), False
        return render_response_with_detail(
            self.name, "Translate",
            "Translation failed.",
            result["error"],
        ), False

    # -- command handlers ---------------------------------------------------
    def handle(self, raw: str, _corrected: bool = False) -> tuple[str, bool]:
        """Handle one line of input.

        Returns ``(hud_text, should_exit)``. ``hud_text`` is a rendered
        HUD card (optionally followed by a DETAIL block) or the
        special string ``__CLEAR__`` for ``clear``.
        """
        parsed = parse_command(raw)
        name, args = parsed.name, parsed.args
        text = parsed.args if name not in ("unknown", "empty") else raw.strip()
        # The raw text (wake word stripped) for persona/math/question routing.
        from dispatcher import strip_wake_word
        plain = strip_wake_word(raw).strip()

        if name == "empty":
            # Phase 4: typing just the wake word ("hey Salvino") is a
            # greeting, not a prompt to read the help card.
            if WAKE_WORD.lower() in raw.lower():
                greeted = greet(raw, self.memory)
                if greeted["handled"]:
                    return render_response_with_detail(
                        self.name, "Greeting", greeted["hud"],
                        greeted["detail"]), False
            return render_response(self.name, "Ready", "Say 'help' for commands."), False

        # Phase 5 — LLM FIRST for natural language. When an LLM is
        # configured, the raw input goes straight to the brain: no
        # intent classifier, no confidence threshold, no pre-route
        # deciding for it. The brain reasons and either answers
        # directly or calls a tool. When there is no LLM (or it
        # fails), _brain_pipeline returns None and the Phase 4
        # fast paths + Phase 3 classifier below are the fallback —
        # labelled honestly as the local brain.
        if name == "unknown":
            brain_out = self._brain_pipeline(plain)
            if brain_out is not None:
                return brain_out
            greeted = greet(plain, self.memory)
            if greeted["handled"]:
                return render_response_with_detail(
                    self.name, "Greeting", greeted["hud"],
                    greeted["detail"]), False
            if is_date_time_question(plain):
                return self._date_time_pipeline(plain)

        if name == "exit" or name == "quit":
            # Phase 9: the session becomes an episode before
            # goodbye — automatic, visible, deletable.
            episode = self.save_today_episode()
            if episode is not None:
                return render_response_with_detail(
                    self.name, "Goodbye", "Glasses off. See you.",
                    f"Saved today's episode [{episode['date']}]: "
                    f"{episode['summary']}\n"
                    "See it with 'memory', delete it with "
                    "'forget <text>'."), True
            return render_response(self.name, "Goodbye", "Glasses off. See you."), True

        if name == "memory":
            return render_response_with_detail(
                self.name, "Memory",
                "Here's what I remember.",
                self.memory.describe()), False

        if name == "save today":
            episode = self.save_today_episode()
            if episode is None:
                return render_response_with_detail(
                    self.name, "Memory",
                    "Nothing to save yet.",
                    "No exchanges this session — talk to me "
                    "first, then 'save today'."), False
            return render_response_with_detail(
                self.name, "Memory", "Saved today's episode.",
                f"[{episode['date']}] {episode['summary']}"), False

        if name == "forget":
            return self._forget_command(args), False

        if name == "help":
            return render_card("Help", HELP_LINES, agent_name=self.name), False

        if name == "clear":
            return "__CLEAR__", False

        if name == "time":
            now = datetime.now().strftime("%H:%M, %a %d %b %Y")
            return render_response(self.name, "Time", now), False

        if name == "battery":
            return render_response(
                self.name, "Battery", f"{self.battery}% — simulated"
            ), False

        if name == "photo":
            record = self.camera.take_photo()
            self._drain_battery()
            return render_response(
                self.name, "Photo",
                f"Saved {record['filename']}",
            ), False

        if name == "record":
            result = self.camera.toggle_recording()
            if isinstance(result, dict):
                self._drain_battery()
                return render_response(
                    self.name, "Video",
                    f"Saved {result['filename']} "
                    f"({result.get('duration_seconds', 0)}s)",
                ), False
            return render_response(self.name, "Video", str(result)), False

        if name == "look":
            if not args:
                return render_error(
                    self.name, "Look at what? Try: look <description>"
                ), False
            scene = describe_scene(args)
            self.last_scene = scene
            detail = scene["summary"]
            if scene["detected"]:
                detail += " (Real image analysis — basic facts only, no VLM yet.)"
            else:
                detail += " (Not camera-detected.)"
            return render_response_with_detail(
                self.name, "Look", format_scene_for_hud(scene), detail
            ), False

        if name == "what do you see":
            if self.last_scene is None:
                return render_response(
                    self.name, "Look", "Nothing yet — try: look <description>"
                ), False
            return render_response_with_detail(
                self.name, "Look",
                format_scene_for_hud(self.last_scene),
                self.last_scene["summary"],
            ), False

        if name == "ask":
            if not args:
                return render_error(self.name, "Ask what? Try: ask <question>"), False
            return self._ask_pipeline(args)

        if name in ("calc", "solve", "derivative", "integral",
                    "simplify", "limit"):
            if not args and name not in ("derivative", "integral"):
                return render_error(self.name, f"Try: {name} <expression>"), False
            full = f"{name} {args}".strip() if args else name
            return self._math_pipeline(full)

        if name == "remember":
            if not args:
                return render_response_with_detail(
                    self.name, "Memory", "I remember this about you:",
                    self.memory.summary(),
                ), False
            fact = self.memory.remember(args)
            return render_response_with_detail(
                self.name, "Memory", "Noted. I'll remember that.",
                f"Stored: {fact['text']}\nKey: {fact['key']} = {fact['value']}",
            ), False

        if name == "translate":
            return self._translate_pipeline(args)


        if name == "listen":
            heard = voice.listen_once(recognizer=self.voice_recognizer)
            if heard["text"]:
                text = heard["text"]
                inner, should_exit = self.handle(text)
                return inner + f"\n\nHeard ({heard['engine']}): \"{text}\"", should_exit
            detail = (heard["error"] + "\n" + voice.INSTALL_HELP
                      if heard["error"] else voice.INSTALL_HELP)
            return render_response_with_detail(
                self.name, "Listen", "Voice unavailable.",
                detail,
            ), False

        if name == "missed":
            recent = self.missed.recent(5)
            if not recent:
                return render_response(
                    self.name, "Missed", "No misses yet — nice."), False
            lines = [f"- \"{m['input']}\" -> {m['predicted_intent']} "
                     f"({m['confidence']})" for m in recent]
            return render_response_with_detail(
                self.name, "Missed",
                f"{self.missed.count()} thing(s) I didn't get.",
                "\n".join(lines) + "\n\nTeach me: "
                "teach <what you said> -> <intent>",
            ), False

        if name == "teach":
            parsed_teach = parse_teach(args)
            if parsed_teach is None:
                return render_error(
                    self.name,
                    "Use: teach <what you said> -> <intent>",
                ), False
            example, intent = parsed_teach
            taught = teach_intent(self.classifier, example, intent)
            title = "Learned" if taught["ok"] else "Teach"
            return render_response_with_detail(
                self.name, title,
                "Got it — I'll remember that." if taught["ok"]
                else "I couldn't learn that.",
                taught["detail"],
            ), False

        # -- Phase 3 reasoning pipeline (Understand -> Think -> Respond -> Learn)
        # Follow-ups use conversation memory: "and its derivative?"
        # means the derivative of the last maths expression, and
        # "tell me more" re-asks the last topic.
        low_plain = plain.lower()
        if self.last_math_expr and re.search(
                r"\b(derivative|integral)\b", low_plain) \
                and low_plain.startswith(("and ", "what about", "and what")):
            kind = "derivative" if "derivative" in low_plain else "integral"
            return self._math_pipeline(f"{kind} of {self.last_math_expr}")
        if low_plain in ("tell me more", "and more", "go on") and self.last_topic:
            return self._ask_pipeline(self.last_topic)

        # Auto-correct a mistyped command once ("photot" -> "photo").
        # Phase 4: never auto-correct TO an exit command — "que" is
        # distance 2 from "quit", and that bug shut Salvino down.
        if not _corrected and parsed.suggestion:
            first = low_plain.split()[0] if low_plain.split() else ""
            fixed = correct_command(first, KNOWN_COMMANDS)
            if fixed and fixed != first and fixed not in ("exit", "quit"):
                rest = plain[len(first):].strip()
                inner, should_exit = self.handle(
                    (fixed + " " + rest).strip(), _corrected=True)
                return inner + f"\n\n(Understood '{fixed}'.)", should_exit

        # Understand: spell-correct, then classify the intent.
        # The classifier LEARNED these intents from examples in
        # data/intents.json — it is not a keyword list.
        corrected, spelling_changes = correct_text(plain)
        spelling_note = ""
        if spelling_changes:
            spelling_note = "\n\n(Spelling: " + ", ".join(
                f"{a} -> {b}" for a, b in spelling_changes) + ".)"
        result = self.classifier.classify(corrected)
        intent = result["intent"]
        confidence = result["confidence"]

        if confidence >= CONFIDENCE_THRESHOLD:
            trace = self._trace(result)
            # Think + Respond, by intent.
            if intent in ("empathy_distress", "empathy_lonely"):
                composed = compose_empathy(plain)
                return render_response_with_detail(
                    self.name, "Empathy", composed["hud"],
                    composed["detail"] + "\n\n" + trace,
                ), False
            # Phase 4: greeting HAS a handler now (persona.greet).
            # It answers in the user's language and never logs a
            # miss — "hi Salvino" used to classify at 0.853 and
            # still fall through to "I'm not sure".
            if intent == "greeting":
                greeted = greet(plain, self.memory)
                if greeted["handled"]:
                    return render_response_with_detail(
                        self.name, "Greeting", greeted["hud"],
                        greeted["detail"] + "\n\n" + trace,
                    ), False
            # Phase 4: date/time questions, in the user's language.
            if intent in ("time", "date_time"):
                out, should_exit = self._date_time_pipeline(corrected)
                return out + "\n\n" + trace, should_exit
            # Phase 4: exit ONLY on an explicit exit word. The
            # classifier may predict "exit" for a phrase like
            # "I'm leaving", but that is not an exit word — it
            # falls through to the clarify path instead of
            # shutting the glasses down.
            if intent == "exit":
                if is_exit_text(plain):
                    return render_response(
                        self.name, "Goodbye", "Glasses off. See you."), True
            if intent in ("smalltalk_how_are_you", "thanks",
                          "identity", "personal_memory", "opinion"):
                personal = respond_personal(plain, self.memory, self.last_topic)
                if personal["handled"]:
                    return render_response_with_detail(
                        self.name, personal["kind"].title(),
                        personal["hud"],
                        personal["detail"] + "\n\n" + trace,
                    ), False
            if intent == "ask_factual":
                out, should_exit = self._ask_pipeline(corrected)
                return out + spelling_note + "\n\n" + trace, should_exit
            if intent == "ask_formula":
                topic = extract_formula_topic(corrected) or corrected
                out, should_exit = self._formula_pipeline(topic)
                return out + "\n\n" + trace, should_exit
            if intent in ("math_solve", "math_calc"):
                return self._math_pipeline(corrected)
            if intent == "translate":
                return self._translate_pipeline(corrected)
            if intent in ("photo", "record", "time", "battery", "help",
                          "clear", "listen"):
                inner, should_exit = self.handle(intent, _corrected=True)
                return inner, should_exit
            if intent == "look":
                rest = corrected[4:].strip() if corrected.lower().startswith("look") else corrected
                return self.handle(("look " + rest).strip(), _corrected=True)
            if intent == "remember":
                rest = corrected[8:].strip() if corrected.lower().startswith("remember") else corrected
                return self.handle(("remember " + rest).strip(), _corrected=True)
            if intent == "what_do_you_see":
                return self.handle("what do you see", _corrected=True)

        # Low confidence: try the old deterministic fallbacks first
        # (formula topic, bare maths, bare question) — they catch
        # things the classifier missed without guessing.
        formula_topic = extract_formula_topic(plain)
        if formula_topic:
            return self._formula_pipeline(formula_topic)
        if is_math_input(plain):
            return self._math_pipeline(plain)
        if looks_like_question(plain):
            text_out, should_exit = self._ask_pipeline(corrected)
            return text_out + spelling_note, should_exit

        # Learn: log the miss, then ask a clarifying question
        # instead of guessing wrong or saying Unknown.
        self.missed.log(plain, intent, confidence)
        ranked = result.get("scores") or {}
        top_two = list(ranked.items())[:2]
        guess = (f"Did you mean '{top_two[0][0]}'?"
                 if top_two and top_two[0][1] >= 0.2 else
                 "I didn't quite get that.")
        detail = (f"{self._trace(result)}\n\n"
                  f"Logged as a miss — teach me with:\n"
                  f"teach {plain} -> <intent>\n\n"
                  f"Try 'help' for commands.")
        return render_response_with_detail(
            self.name, "Hmm",
            f"I'm not sure I got that. {guess}",
            detail,
        ), False


def _server_client(base_url: str) -> None:
    """Phase 10 thin terminal client: the brain lives in
    ``server.py``; this loop only sends text and renders the
    card JSON it gets back (stdlib urllib, no new deps).

        python agent.py --server http://localhost:8000

    Token comes from SALVINO_TOKEN when the server requires it.
    """
    import json
    import urllib.error
    import urllib.request

    base = base_url.rstrip("/")
    token = os.environ.get("SALVINO_TOKEN", "")
    print(render_response(AGENT_NAME, "Ready",
                          f"{AGENT_NAME} via {base} — thin client, "
                          "brain on the server."))
    while True:
        try:
            raw = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not raw.strip():
            continue
        req = urllib.request.Request(
            base + "/ask",
            data=json.dumps({"text": raw}).encode("utf-8"),
            headers={"Content-Type": "application/json",
                     "X-Salvino-Token": token},
            method="POST")
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                card = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            print(render_error(
                AGENT_NAME,
                f"Server said {exc.code} — check SALVINO_TOKEN."))
            continue
        except Exception as exc:  # URLError etc: honest offline
            print(render_error(
                AGENT_NAME,
                f"Cannot reach {base} ({exc}). Is uvicorn running?"))
            continue
        print(render_response_with_detail(
            AGENT_NAME, card.get("title") or "Salvino",
            card.get("body") or "", card.get("detail") or "",
            card.get("source") or ""))
        if card.get("should_exit"):
            break


def main() -> None:
    """REPL loop: read a line, handle it, print the HUD card.

    ``python agent.py --server http://localhost:8000`` runs the
    Phase 10 thin client instead (brain in server.py).
    ``python agent.py --voice`` runs the Phase 11 continuous
    listening loop (wake word -> record -> transcribe -> answer
    out loud; needs requirements-voice.txt).
    """
    import sys
    if "--voice" in sys.argv:
        from voice import run_voice_loop
        run_voice_loop(Agent())
        return
    if "--server" in sys.argv:
        idx = sys.argv.index("--server")
        url = (sys.argv[idx + 1] if idx + 1 < len(sys.argv)
               else "http://localhost:8000")
        _server_client(url)
        return
    agent = Agent()
    print(render_response(agent.name, "Ready",
                          f"{agent.name} online. Type 'help' — or '{WAKE_WORD}, ...'"))
    print(f"(Wake word: '{WAKE_WORD}' — simulated by typing it.)")
    while True:
        try:
            raw = input("\n> ")
        except (EOFError, KeyboardInterrupt):
            print()
            episode = agent.save_today_episode()
            if episode is not None:
                print(f"Saved today's episode "
                      f"[{episode['date']}]: {episode['summary']}")
            break
        hud_text, should_exit = agent.handle(raw)
        if hud_text == "__CLEAR__":
            os.system("cls" if os.name == "nt" else "clear")
            continue
        print(hud_text)
        if should_exit:
            break


if __name__ == "__main__":
    main()
