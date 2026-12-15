"""Command dispatcher — turn typed text into an action.

Concept: a voice assistant does this in stages, and keeping the
stages separate makes each one testable:
  1. Strip the wake word ("hey Salvino, ...") — Phase 0 text, Phase 1
     real wake-word detection.
  2. Exact match for commands with no arguments (help, photo, ...).
  3. Prefix / argument parsing for commands with arguments
     (``look ...``, ``ask ...``, ``translate ... to ...``).
  4. Fuzzy fallback: if the user mistyped, suggest the closest known
     command instead of silently failing.
  5. Unknown: reply with a help hint, never crash.

This is deliberately simpler than Casper's six-stage dispatcher —
Phase 0 proves the loop works; the richer stages can be ported over
in Phase 1 if David wants them.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass

from config import WAKE_WORD
from language import SPANISH_KEEP_WORDS, is_exit_text

KNOWN_COMMANDS = [
    "help", "look", "photo", "record", "ask", "translate",
    "time", "battery", "what do you see", "clear", "exit", "quit",
    "listen", "remember", "solve", "calc", "derivative", "integral",
    "simplify", "limit", "missed", "teach",
    # Phase 9 memory commands: list / delete / save the episode.
    "memory", "forget", "save today",
]

# Phase 1.5: exit aliases — "bye"/"close" must exit like "exit".
# Phase 4: "chau" and "hasta luego" added; exit is matched ONLY
# exactly (see language.is_exit_text) — never fuzzily.
EXIT_ALIASES = {"bye", "goodbye", "close", "quit", "salir", "adios",
                "adiós", "exit", "chau", "hasta luego"}


@dataclass
class ParsedCommand:
    """Result of parsing one line of input."""
    name: str            # canonical command name, or "unknown"
    args: str = ""       # everything after the command word
    raw: str = ""        # original input, for debugging
    suggestion: str = ""  # fuzzy suggestion, "" if none


def strip_wake_word(text: str) -> str:
    """Remove a leading wake word, if present.

    Accepts "hey Salvino", "hey Salvino,", "hey Salvino take a photo",
    case-insensitive. Text without the wake word is returned as-is —
    in Phase 0 the user may type a bare command.
    """
    stripped = text.strip()
    lower = stripped.lower()
    wake = WAKE_WORD.lower()
    if lower == wake:
        return ""
    if lower.startswith(wake + " ") or lower.startswith(wake + ","):
        # Cut off the wake word plus the following space/comma+space.
        rest = stripped[len(wake):].lstrip(" ,")
        return rest
    return stripped


def parse_command(raw: str) -> ParsedCommand:
    """Parse *raw* input into a ParsedCommand (stages 1-5)."""
    text = strip_wake_word(raw)
    lower = text.lower().strip()
    if not lower:
        return ParsedCommand(name="empty", raw=raw)

    # Stage 2 — exact match (longest first so "what do you see"
    # wins over a shorter prefix).
    # Phase 1.5: exit aliases ("bye", "close", ...) exit like "exit".
    # Phase 4: exit is EXACT ONLY — is_exit_text() matches whole
    # tokens after stripping punctuation and the agent's name.
    # "que dia es hoy?" must never exit: "que" is not "quit",
    # however close difflib thinks they are.
    if is_exit_text(text):
        return ParsedCommand(name="exit", raw=raw)
    for name in sorted(KNOWN_COMMANDS, key=len, reverse=True):
        if lower == name:
            return ParsedCommand(name=name, raw=raw)

    # Stage 3 — prefix / argument parsing.
    for name in ("what do you see", "translate", "look", "ask",
                 "remember", "forget", "solve", "calc", "derivative",
                 "integral", "simplify", "limit", "teach"):
        if lower.startswith(name + " "):
            return ParsedCommand(name=name, args=text[len(name):].strip(), raw=raw)
        if lower.startswith(name):
            # e.g. "look" with no args is handled by exact match above;
            # this branch only fires for "look..." without a space.
            pass

    # Stage 4 — fuzzy fallback on the first word.
    # Phase 1.5: lower cutoff 0.6 -> 0.5 so mistyped commands still
    # get a suggestion; the Agent auto-corrects when it is close.
    # Phase 4: SINGLE-WORD inputs only, and exit words are never
    # suggested. "que dia es hoy?" used to suggest "quit" (difflib
    # thinks "que" is close to "quit") and "hola Salvino" suggested
    # a command — a multi-word sentence is not a mistyped command,
    # it belongs to the classifier, not to fuzzy matching.
    first_word = lower.split()[0]
    suggestion = ""
    if len(lower.split()) == 1 and first_word not in SPANISH_KEEP_WORDS:
        candidates = [c.split()[0] for c in KNOWN_COMMANDS
                      if c.split()[0] not in ("exit", "quit")]
        close = difflib.get_close_matches(first_word, candidates, n=1, cutoff=0.5)
        suggestion = close[0] if close else ""
        # Map a single-word suggestion back to its full command name.
        if suggestion:
            for name in KNOWN_COMMANDS:
                if name.split()[0] == suggestion:
                    suggestion = name
                    break

    # Stage 5 — unknown.
    return ParsedCommand(name="unknown", args=text, raw=raw, suggestion=suggestion)


def parse_translate_args(args: str) -> tuple[str, str] | None:
    """Parse ``<text> to <lang>``. Returns (text, lang) or None.

    Examples: "hola to english" -> ("hola", "english")
              "bonjour to spanish" -> ("bonjour", "spanish")
    """
    # Split on the LAST " to " so text containing "to" still works.
    marker = " to "
    idx = args.lower().rfind(marker)
    if idx == -1:
        return None
    text, lang = args[:idx].strip(), args[idx + len(marker):].strip()
    if not text or not lang:
        return None
    return text, lang
