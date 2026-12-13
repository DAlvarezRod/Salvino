"""Bilingual groundwork — Phase 4.

David is Colombian; Spanish is his first language, and Salvino
kept tripping over it: "hola Salvino" was "corrected" to HELP,
"que dia es hoy?" was "corrected" to QUIT and shut the glasses
down. This module is the single source of truth for:

* **Language detection** — Spanish from characteristic words
  (``hola``, ``que``, ``hoy``, ``dia``...), English otherwise.
  Only greeting / date-time / clarify replies are bilingual in
  this phase — the whole agent is NOT translated yet.
* **Spanish keep-words** — words the spell corrector must never
  "correct" (``hola`` -> ``help`` and ``que`` -> ``quit`` were
  real bugs). Imported by ``spell.py``; this module imports
  nothing from the project, so there is no import cycle.
* **Safe exit** — exit triggers ONLY on explicit exit words /
  phrases as whole tokens, after stripping the wake word and
  punctuation. No fuzzy matching, ever: ``que`` is distance 2
  from ``quit`` and must never exit.
* **Date / time in both languages** — Spanish weekday and month
  names, Bogota time (America/Bogota), real ``datetime.now()``,
  never invented.
"""

from __future__ import annotations

import re
import unicodedata
from datetime import datetime

# -- accent / normalisation -------------------------------------------------
def strip_accents(text: str) -> str:
    """Remove accents: 'qué' -> 'que', 'adiós' -> 'adios'."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def normalize_text(text: str) -> str:
    """Lowercase, accent-free, punctuation-free, single spaces.

    Used for matching (exit, greetings, date/time) — never for
    display, so the user still sees their own words.
    """
    lowered = strip_accents(text.lower())
    lowered = re.sub(r"[^a-z0-9 ]+", " ", lowered)
    return re.sub(r"\s+", " ", lowered).strip()


def tokens(text: str) -> list[str]:
    """Accent-free lowercase word tokens."""
    return normalize_text(text).split()


# -- Spanish ------------------------------------------------------------------
# Characteristic Spanish words. Only strong markers are here:
# a word that is also common in English (or a typo of one) would
# mis-detect. "es" is deliberately absent — too short to trust.
# Phase 5: feeling words and common verbs are markers too, so
# "me siento triste" detects as Spanish (the empathy composer
# must answer in Spanish, not English with a Spanish word in it).
SPANISH_MARKERS = {
    "hola", "que", "dia", "dias", "hoy", "fecha", "hora", "gracias",
    "buenos", "buenas", "tal", "como", "estas", "dime", "cual",
    "manana", "ayer", "semana", "mes", "ano", "lunes", "martes",
    "miercoles", "jueves", "viernes", "sabado", "domingo",
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre",
    "diciembre", "por", "favor", "tardes", "noches", "saludos",
    "siento", "estoy", "tengo", "quiero", "puedes", "tienes",
    "sabes", "triste", "solo", "sola", "cansado", "cansada",
    "mal", "estresado", "estresada", "ansioso", "ansiosa",
    "aburrido", "aburrida", "enojado", "enojada", "preocupado",
    "preocupada", "deprimido", "deprimida", "fatal", "agobiado",
    "agobiada", "nervioso", "nerviosa", "asustado", "asustada",
    "feliz", "bien", "contento", "contenta", "dentro", "hace",
    "anos", "meses", "semanas", "horas", "minutos",
}

# Words the spell corrector must NEVER "correct". These are correct
# Spanish, not typos: "hola" is not "help", "que" is not "quit",
# "dia" is not "di". Content cognates (fotosintesis, velocidad)
# are NOT here — spell.py still translates those to English.
SPANISH_KEEP_WORDS = {
    "hola", "que", "dia", "dias", "hoy", "fecha", "hora", "gracias",
    "buenos", "buenas", "tal", "como", "estas", "dime", "cual",
    "manana", "ayer", "semana", "mes", "ano", "lunes", "martes",
    "miercoles", "jueves", "viernes", "sabado", "domingo",
    "enero", "febrero", "marzo", "abril", "mayo", "junio",
    "julio", "agosto", "septiembre", "octubre", "noviembre",
    "diciembre", "por", "favor", "tardes", "noches", "saludos",
    "son", "las", "del", "de", "la", "el", "un", "una", "es",
    "siento", "estoy", "tengo", "quiero", "puedes", "tienes",
    "sabes", "triste", "solo", "sola", "cansado", "cansada",
    "mal", "estresado", "estresada", "ansioso", "ansiosa",
    "aburrido", "aburrida", "enojado", "enojada", "preocupado",
    "preocupada", "deprimido", "deprimida", "fatal", "agobiado",
    "agobiada", "nervioso", "nerviosa", "asustado", "asustada",
    "feliz", "bien", "contento", "contenta", "dentro", "hace",
    "anos", "meses", "semanas", "horas", "minutos",
}


def detect_language(text: str) -> str:
    """'es' when the input has Spanish marker words, else 'en'."""
    words = set(tokens(text))
    return "es" if words & SPANISH_MARKERS else "en"


# -- safe exit ------------------------------------------------------------------
# Explicit exit words only. "hasta luego" / "see you later" are the
# only phrases — both are unambiguous farewells, matched exactly.
EXIT_TOKENS = {
    "bye", "goodbye", "quit", "exit", "close",
    "salir", "adios", "chau",
}
EXIT_PHRASES = {"hasta luego", "see you later"}


def is_exit_text(text: str) -> bool:
    """True only for an explicit exit, as whole tokens.

    ``text`` is the wake-word-stripped input. Punctuation and the
    agent's own name are ignored, so "bye!", "hey Salvino, bye"
    and "bye Salvino" all exit — but "que dia es hoy?" never
    does, because "que" is not an exit word, however close
    difflib thinks it is to "quit".
    """
    words = [w for w in tokens(text) if w != "salvino"]
    if not words:
        return False
    if len(words) == 1 and words[0] in EXIT_TOKENS:
        return True
    return " ".join(words) in EXIT_PHRASES


# -- date / time ---------------------------------------------------------------
WEEKDAYS_ES = ["lunes", "martes", "miércoles", "jueves", "viernes",
               "sábado", "domingo"]
WEEKDAYS_EN = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
               "Saturday", "Sunday"]
MONTHS_ES = ["enero", "febrero", "marzo", "abril", "mayo", "junio",
             "julio", "agosto", "septiembre", "octubre", "noviembre",
             "diciembre"]
MONTHS_EN = ["January", "February", "March", "April", "May", "June",
             "July", "August", "September", "October", "November",
             "December"]


def now_bogota() -> datetime:
    """Current time in America/Bogota (David's timezone).

    Falls back to local time if zoneinfo / tzdata is missing —
    the date is still real, just possibly in the VM's zone.
    """
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/Bogota"))
    except Exception:
        return datetime.now()


def format_date(dt: datetime, lang: str) -> str:
    """'Hoy es domingo 16 de noviembre de 2026' / 'Today is Sunday, November 16, 2026'."""
    if lang == "es":
        return (f"Hoy es {WEEKDAYS_ES[dt.weekday()]} {dt.day} de "
                f"{MONTHS_ES[dt.month - 1]} de {dt.year}")
    return (f"Today is {WEEKDAYS_EN[dt.weekday()]}, "
            f"{MONTHS_EN[dt.month - 1]} {dt.day}, {dt.year}")


def format_time(dt: datetime, lang: str) -> str:
    """'Son las 09:05' (Es la 01:05 at 1 o'clock) / \"It's 09:05\"."""
    hm = dt.strftime("%H:%M")
    if lang == "es":
        return f"Es la {hm}" if dt.hour == 1 else f"Son las {hm}"
    return f"It's {hm}"


def is_time_question(text: str) -> bool:
    """Asking for the time: 'que hora es?', 'what time is it?'."""
    words = set(tokens(text))
    if "hora" in words:
        return True
    norm = normalize_text(text)
    return bool(re.search(
        r"\b(what|whats|tell|current)\b.*\btime\b|\btime is it\b"
        r"|\btime now\b|\bclock\b", norm))


def is_date_question(text: str) -> bool:
    """Asking for the day/date: 'que dia es hoy?', 'what day is it today?'."""
    words = set(tokens(text))
    if words & {"dia", "fecha"}:
        return True
    norm = normalize_text(text)
    return bool(re.search(
        r"\b(what|whats|tell)\b.*\b(date|day)\b|\bday is it\b"
        r"|\bdate today\b|\btoday'?s date\b|\bday of the week\b", norm))


def is_date_time_question(text: str) -> bool:
    """Any date or time question, in English or Spanish."""
    return is_date_question(text) or is_time_question(text)


# -- relative dates ------------------------------------------------------------
# Phase 5: a date question can point at another day — "que dia es
# mañana?" is not today. This is a *computation* (today + N days
# from a real datetime), not a pattern for one phrase: the LLM's
# date tool and the no-LLM date pipeline both call it, and the LLM
# decides which day the user meant. "mañana" / "tomorrow" = +1,
# "ayer" / "yesterday" = -1, "pasado mañana" / "day after
# tomorrow" = +2, "hoy" / "today" = 0. None = no relative word.
def date_shift(text: str) -> int | None:
    """Day offset for a relative-date question, or None."""
    norm = normalize_text(text)
    if re.search(r"\bpasado manana\b|\bday after tomorrow\b", norm):
        return 2
    if re.search(r"\bmanana\b|\btomorrow\b", norm):
        return 1
    if re.search(r"\bayer\b|\byesterday\b", norm):
        return -1
    if re.search(r"\bhoy\b|\btoday\b", norm):
        return 0
    return None


_RELATIVE_LABEL_ES = {2: "Pasado mañana es", 1: "Mañana es",
                      0: "Hoy es", -1: "Ayer fue"}
_RELATIVE_LABEL_EN = {2: "The day after tomorrow is", 1: "Tomorrow is",
                      0: "Today is", -1: "Yesterday was"}


def format_relative_date(dt: datetime, lang: str, shift: int) -> str:
    """'Mañana es martes 17 de noviembre de 2026' / 'Tomorrow is
    Tuesday, November 17, 2026' — *dt* is already the shifted date."""
    if lang == "es":
        label = _RELATIVE_LABEL_ES.get(shift, "Hoy es")
        return (f"{label} {WEEKDAYS_ES[dt.weekday()]} {dt.day} de "
                f"{MONTHS_ES[dt.month - 1]} de {dt.year}")
    label = _RELATIVE_LABEL_EN.get(shift, "Today is")
    return (f"{label} {WEEKDAYS_EN[dt.weekday()]}, "
            f"{MONTHS_EN[dt.month - 1]} {dt.day}, {dt.year}")
