"""Deterministic routing — Phase 7: tiered brain.

Lesson from Dec 13 live validation: tool *availability* is not
tool *use*. llama3.2:3b had web_search and a prompt telling it to
research, and still answered a Bitcoin-price question from memory
("None, I don't have that information"), then answered the next
question ("que dia es mañana?") about Bitcoin — context
contamination. A prompt is a suggestion the model weighs; routing
is a rule the program enforces.

So known categories are decided HERE, in code, before any model
sees the question:

1. ``date``     — date/time questions (EN+ES, incl. relative
                  shifts: "hace 32 años", "in 80 days") always run
                  the date tools. The model never decides, so a
                  previous topic can never contaminate the answer.
2. ``current``  — current-facts questions (price, news, weather,
                  scores, exchange rates, "today/hoy/actual/
                  current/latest") always run web_search FIRST;
                  the model only composes from the results, citing
                  the source. Search failure = honest failure,
                  never an answer from memory.
3. ``personal`` — questions about David / saved memory. Gemini
                  only (or local Ollama); NEVER NVIDIA, whose free
                  tier logs inputs/outputs.
4. ``hard``     — hard reasoning / research synthesis / coding
                  (heuristic below). Nemotron 3 Ultra via NVIDIA
                  NIM, with ONLY the current message — no history,
                  no memory facts.
5. ``knowledge``— research-shaped questions (what is, explain,
                  formula, who was, difference between, how does,
                  define; EN+ES). Phase 8.1: first eval scored
                  knowledge 6/10 because the daily tier answered
                  from memory without citing, so research runs
                  FIRST, always. Phase 8.2: that research is
                  Wikipedia first (free API, no bot check — the
                  re-run dropped to 43/50 when the old search
                  provider rate-limited back-to-back eval
                  searches); web_search is the fallback on a
                  Wikipedia miss.
6. ``daily``    — everything else. Gemini Flash-Lite, else local
                  Ollama offline fallback.

Escalation: the daily tier may also signal a question is hard by
starting its reply with ``[ESCALATE]``; the brain then re-routes
that one message to Nemotron (current message only). Heuristic
detection catches the obvious cases up front; the marker covers
the rest. Both are deliberately simple and documented — Phase 8's
eval set will measure whether they earn their keep.
"""

from __future__ import annotations

import re

from language import (date_shift as _relative_day_shift,
                      detect_language, is_date_time_question,
                      normalize_text)

# -- date routing ------------------------------------------------------------

_UNIT_WORDS = {
    "dia": "days", "dias": "days", "day": "days", "days": "days",
    "semana": "weeks", "semanas": "weeks",
    "week": "weeks", "weeks": "weeks",
    "mes": "months", "meses": "months",
    "month": "months", "months": "months",
    "ano": "years", "anos": "years",
    "year": "years", "years": "years",
}

# "hace 32 años" / "32 years ago" -> -32 years
# "dentro de 80 días" / "in 80 days" / "80 days from now" -> +80 days
_SHIFT_RE = re.compile(
    r"(?:hace|dentro de|en|in|within)?\s*(\d+)\s+"
    r"(dias?|semanas?|mes(?:es)?|anos?|days?|weeks?|months?|years?)\b"
    r"(\s+(?:ago|from now|despues|later))?")
_PAST_RE = re.compile(r"\b(hace|ago|fue|was|ayer|yesterday|pasado|last)\b")
_DATE_WORDS_RE = re.compile(
    r"\b(dia|fecha|date|day|hora|time|hoy|today|manana|tomorrow|"
    r"ayer|yesterday|cuando|when)\b")


def parse_date_route(text: str) -> dict | None:
    """Date-tool arguments for a date/time question, else None.

    Returns {"tool": "get_datetime"|"date_shift", "args": {...}}.
    Relative words (mañana/tomorrow/ayer/...) and explicit shifts
    ("hace 32 años", "in 80 days") become date_shift; a plain
    "what time/day is it" becomes get_datetime.
    """
    norm = normalize_text(text)
    lang = detect_language(text)
    shift_match = _SHIFT_RE.search(norm)
    if shift_match and (_DATE_WORDS_RE.search(norm)
                        or _PAST_RE.search(norm)
                        or "dentro" in norm or "from now" in norm):
        amount = int(shift_match.group(1))
        unit = _UNIT_WORDS[shift_match.group(2)]
        past = bool(_PAST_RE.search(norm)) and "dentro" not in norm \
            and "from now" not in norm
        if past:
            amount = -amount
        return {"tool": "date_shift",
                "args": {"unit": unit, "amount": amount,
                         "language": lang}}
    if is_date_time_question(text):
        rel = _relative_day_shift(text)
        if rel:
            return {"tool": "date_shift",
                    "args": {"unit": "days", "amount": rel,
                             "language": lang}}
        return {"tool": "get_datetime", "args": {"language": lang}}
    # Bare relative follow-ups: "¿y mañana?", "and yesterday?"
    if re.fullmatch(r"[\s¿?yand,]*"
                    r"(manana|tomorrow|ayer|yesterday|"
                    r"pasado manana|day after tomorrow)[\s?]*", norm):
        rel = _relative_day_shift(text)
        if rel:
            return {"tool": "date_shift",
                    "args": {"unit": "days", "amount": rel,
                             "language": lang}}
    return None


# -- current-facts routing ----------------------------------------------------

_CURRENT_RE = re.compile(
    r"\b(price|precio|cotizacion|exchange rate|tipo de cambio|"
    r"tasa de cambio|dolar|dollar|bitcoin|btc|ethereum|"
    r"weather|clima|temperatura|forecast|pronostico|"
    r"news|noticias|titulares|headlines|"
    r"score|marcador|resultado del partido|"
    r"current|currently|actual|actualmente|latest|ultima|ultimo|"
    r"right now|ahora mismo|en este momento|"
    r"stock|bolsa|acciones|trm)\b")
_TODAY_RE = re.compile(r"\b(today|hoy)\b")


def is_current_facts_question(text: str) -> bool:
    """Needs live data: prices, news, weather, scores, rates,
    or an explicit today/hoy/current marker on a factual ask."""
    norm = normalize_text(text)
    if _CURRENT_RE.search(norm):
        return True
    # "what happened today" / "que paso hoy" — today as a fact
    # anchor, not a date question (date routing ran first).
    if _TODAY_RE.search(norm) and re.search(
            r"\b(what|que|happened|paso|pasando|going on|"
            r"hay|is there)\b", norm):
        return True
    return False


# -- personal routing ----------------------------------------------------------

_PERSONAL_RE = re.compile(
    r"\b(my name|mi nombre|who am i|quien soy|"
    r"what do you (know|remember) about me|"
    r"que (sabes|recuerdas) de mi|"
    r"remember about me|recuerdas de mi|"
    r"my (studies|career|university|project|schedule|age|"
    r"birthday|email)|"
    r"mi (carrera|universidad|proyecto|horario|edad|cumpleanos|"
    r"correo)|"
    r"where do i (study|live|work)|donde (estudio|vivo|trabajo)|"
    r"what am i (studying|building|working on)|"
    r"que estoy (estudiando|construyendo|haciendo))\b")


def is_personal_question(text: str) -> bool:
    """About David / saved memory — Gemini only, never NVIDIA."""
    return bool(_PERSONAL_RE.search(normalize_text(text)))


# Phase 9: past-recall questions are personal by definition —
# they ask Salvino to search its episodic memory, so they route
# personal (Gemini/local only, recall injected) and must win
# over current/knowledge patterns they may contain ("what did
# we decide about the bitcoin price?" is a memory question,
# not a price lookup).
_RECALL_RE = re.compile(
    r"\b(what did (we|you|i) (decide|say|talk|discuss|agree)|"
    r"remember when|do you remember|did we (decide|talk|discuss)|"
    r"what (happened|did we do) (yesterday|last|on)|"
    r"when did (we|i|you)|"
    r"que (decidimos|dijimos|hablamos|acordamos)|"
    r"te acuerdas|recuerdas cuando|"
    r"cuando (decidimos|hablamos|fue que)|"
    r"que (paso|hicimos) (ayer|la semana|el otro))\b")


def is_recall_question(text: str) -> bool:
    """Asks about the shared past — episodic recall, personal
    route, memory injected, never NVIDIA."""
    return bool(_RECALL_RE.search(normalize_text(text)))


# -- hard-question heuristic (escalation) --------------------------------------

_HARD_RE = re.compile(
    r"\b(prove|proof|demuestra|demostracion|"
    r"derive|derivation|deduce|"
    r"debug|refactor|implement|algorithm|algoritmo|"
    r"complexity|complejidad|big o|"
    r"compare and contrast|compara|trade-?offs?|"
    r"design (a|an|the)|disena|architecture|arquitectura|"
    r"step by step|paso a paso|"
    r"write (a|an|the) (function|program|script|code)|"
    r"escribe (una|un|el) (funcion|programa|script|codigo)|"
    r"explain in depth|explica en detalle|"
    r"analyze|analiza|evaluate|evalua)\b")


def is_hard_question(text: str) -> bool:
    """Heuristic: proof/coding/design/analysis asks, or a long
    multi-part question. Deliberately conservative — the daily
    tier's [ESCALATE] marker is the second chance."""
    norm = normalize_text(text)
    if _HARD_RE.search(norm):
        return True
    # Long multi-part questions: >40 words with 2+ question marks
    # or explicit sub-parts.
    if len(norm.split()) > 40 and norm.count("?") >= 2:
        return True
    return False


# -- knowledge routing (Phase 8.1) ----------------------------------------------

_KNOWLEDGE_RE = re.compile(
    r"\b(what (is|are|was|were)|que (es|son|era|eran)|"
    r"explain|explica|explicame|"
    r"formula|"
    r"who (was|is|were)|quien (fue|es|era)|"
    r"difference between|diferencia entre|"
    r"how (does|do|did)|como funciona|"
    r"define|definicion de|meaning of|significado de)\b")


def is_knowledge_question(text: str) -> bool:
    """Research-shaped: definition/explanation/formula/history.
    Runs after personal/hard/current, so it cannot steal those."""
    return bool(_KNOWLEDGE_RE.search(normalize_text(text)))


# Topic extraction for the Wikipedia-first knowledge route
# (Phase 8.2): strip the question scaffolding, keep the subject.
# Accents are matched as written (the router's normalize_text is
# for classification; a Wikipedia topic keeps its accents).
_TOPIC_PREFIX_RES = (
    # formula asks first — longest scaffolding wins
    re.compile(r"^(?:what (?:is|are) )?(?:the )?formula "
               r"(?:for|of) ", re.I),
    re.compile(r"^(?:cu[aá]l es |qu[eé] es )?(?:la )?f[oó]rmula "
               r"(?:de|para) ", re.I),
    re.compile(r"^(?:what is )?the difference between ", re.I),
    re.compile(r"^(?:cu[aá]l es )?la diferencia entre ", re.I),
    re.compile(r"^difference between ", re.I),
    re.compile(r"^diferencia entre ", re.I),
    re.compile(r"^(?:what|who) (?:is|are|was|were) ", re.I),
    re.compile(r"^(?:qu[eé]|qui[eé]n) (?:es|son|era|eran|fue) ",
               re.I),
    re.compile(r"^(?:explain|define|describe) ", re.I),
    re.compile(r"^(?:expl[ií]came|explica|define|describe) ",
               re.I),
    re.compile(r"^(?:the )?meaning of ", re.I),
    re.compile(r"^(?:el )?significado de ", re.I),
    re.compile(r"^(?:la )?definici[oó]n de ", re.I),
    re.compile(r"^how (?:does|do|did) ", re.I),
    re.compile(r"^c[oó]mo funciona(?:n)? ", re.I),
    re.compile(r"^tell me about ", re.I),
    re.compile(r"^h[aá]blame de ", re.I),
)
_TOPIC_ARTICLE_RE = re.compile(
    r"^(?:the|a|an|el|la|los|las|un|una|unos|unas) ", re.I)
_TOPIC_TRAILING_RE = re.compile(
    r"\s+(?:work|works|funciona|funcionan)$", re.I)


def knowledge_topic(text: str) -> str:
    """The subject of a knowledge question, for Wikipedia lookup.

    "what is photosynthesis?" -> "photosynthesis";
    "¿qué es la fotosíntesis?" -> "fotosíntesis";
    "what is the formula of a triple integral?" ->
    "triple integral"; "how does a waveguide work?" ->
    "waveguide". Falls back to the cleaned question itself —
    Wikipedia opensearch is forgiving, and a miss falls back to
    web_search in the brain, never to memory.
    """
    topic = " ".join((text or "").strip().split())
    topic = re.sub(r"^hey salvino[, ]*", "", topic, flags=re.I)
    topic = topic.strip(" ¿?¡!")
    for rx in _TOPIC_PREFIX_RES:
        stripped = rx.sub("", topic, count=1)
        if stripped != topic:
            topic = stripped
            break
    topic = _TOPIC_TRAILING_RE.sub("", topic)
    topic = _TOPIC_ARTICLE_RE.sub("", topic)
    return topic.strip(" ¿?¡!")


# -- the router -----------------------------------------------------------------

def route_question(text: str) -> dict:
    """{"route": date|current|personal|hard|knowledge|daily}.

    Order is the policy: date, current (search before memory),
    personal (privacy), hard (escalation), knowledge (search
    before memory, Phase 8.1), then daily.
    """
    date = parse_date_route(text)
    if date is not None:
        return {"route": "date", **date}
    if is_recall_question(text):
        # Phase 9: memory of the shared past beats live-data
        # words the question may contain.
        return {"route": "personal", "recall": True}
    if is_current_facts_question(text):
        return {"route": "current"}
    if is_personal_question(text):
        return {"route": "personal"}
    if is_hard_question(text):
        return {"route": "hard"}
    if is_knowledge_question(text):
        return {"route": "knowledge"}
    return {"route": "daily"}
