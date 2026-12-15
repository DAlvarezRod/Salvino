"""Salvino's tool registry — Phase 5 v2 (native function calling).

Separation of concerns, the rule David set for this phase:

* ``brain.py`` REASONS — it decides *which* tool fits, and what
  arguments to pass. It never executes anything itself.
* This module EXECUTES — it validates arguments against a JSON
  Schema and runs exactly one registered function. It never
  reasons, never calls the LLM, never touches the network except
  through the executors the agent injects.
* ``agent.py`` does I/O — it builds the executor with the real
  tools (Wikipedia, SymPy, the camera, memory) and hands it to
  the brain.

Why a registry, not a free-form call: a language model is good
at meaning and bad at restraint. If it could call anything, a
hallucinated tool name or a wrong argument could delete memory,
run a shell command, or shut the glasses down. So every tool the
model may call is declared here, with a JSON Schema (the same
shape Ollama's ``/api/chat`` ``tools`` array and OpenAI's
function calling use), and Python validates every argument
*before* executing:

* unknown tool name → rejected, never executed
* unknown property → rejected
* wrong type (a string where an integer belongs) → rejected
* missing required field → rejected
* enum / range violation → rejected
* ``save_memory`` without explicit user authorisation → rejected

Nothing in this module runs arbitrary code. The only functions
that can ever run are the ones in ``AUTHORIZED_TOOLS``, with
arguments that passed validation. ``bool`` is not accepted where
``integer`` is expected (Python's ``isinstance(True, int)`` trap).

Date arithmetic is stdlib only (``datetime`` + ``calendar``):
months and years shift with month-end clamping, so
2024-02-29 + 1 year is 2025-02-28, never a crash, and
Jan 31 + 1 month is Feb 28 (or Feb 29 in a leap year).
"""

from __future__ import annotations

import calendar
import json
import re
from datetime import date, datetime, timedelta

from language import (
    MONTHS_EN,
    MONTHS_ES,
    WEEKDAYS_EN,
    WEEKDAYS_ES,
    format_time,
    now_bogota,
)

# ---------------------------------------------------------------------------
# Date arithmetic (stdlib only)
# ---------------------------------------------------------------------------

def add_months(dt: datetime, months: int) -> datetime:
    """Shift *dt* by *months* (negative allowed), clamping the day
    to the last day of the target month. Jan 31 + 1 month is
    Feb 28 (Feb 29 in a leap year); Mar 31 - 1 month is Feb 28/29."""
    total = (dt.year * 12 + (dt.month - 1)) + months
    year, month0 = divmod(total, 12)
    month = month0 + 1
    last_day = calendar.monthrange(year, month)[1]
    return dt.replace(year=year, month=month, day=min(dt.day, last_day))


def add_years(dt: datetime, years: int) -> datetime:
    """Shift *dt* by *years* (negative allowed). Feb 29 + 1 year
    is Feb 28 — the day is clamped, never a crash."""
    try:
        return dt.replace(year=dt.year + years)
    except ValueError:
        # Only Feb 29 can fail: clamp to Feb 28 of the target year.
        return dt.replace(year=dt.year + years, month=2, day=28)


def shift_date(base: datetime, unit: str, amount: int) -> datetime:
    """Shift *base* by *amount* *unit*s.

    unit: "days" | "weeks" | "months" | "years". Amount may be
    negative (the past) or positive (the future)."""
    if unit == "days":
        return base + timedelta(days=amount)
    if unit == "weeks":
        return base + timedelta(weeks=amount)
    if unit == "months":
        return add_months(base, amount)
    if unit == "years":
        return add_years(base, amount)
    raise ValueError(f"Unknown unit: {unit!r}")


def format_shifted_date(target: datetime, lang: str,
                        unit: str | None = None,
                        amount: int | None = None) -> str:
    """A shifted date as a full, weekday-bearing string.

    "miércoles 16 de noviembre de 1994" / "Wednesday, November 16,
    1994". The weekday matters: "¿qué fecha fue hace 32 años?"
    is answered with the date *and* its weekday, so David can
    check it. Day-relative labels ("Mañana es…", "Ayer fue…")
    are used only for ±1/±2 days, where they read naturally.
    """
    if lang == "es":
        body = (f"{WEEKDAYS_ES[target.weekday()]} {target.day} de "
                f"{MONTHS_ES[target.month - 1]} de {target.year}")
        if unit == "days" and amount == 1:
            return f"Mañana es {body}"
        if unit == "days" and amount == -1:
            return f"Ayer fue {body}"
        if unit == "days" and amount == 2:
            return f"Pasado mañana es {body}"
        if unit == "days" and amount == 0:
            return f"Hoy es {body}"
        return body
    body = (f"{WEEKDAYS_EN[target.weekday()]}, "
            f"{MONTHS_EN[target.month - 1]} {target.day}, {target.year}")
    if unit == "days" and amount == 1:
        return f"Tomorrow is {body}"
    if unit == "days" and amount == -1:
        return f"Yesterday was {body}"
    if unit == "days" and amount == 2:
        return f"The day after tomorrow is {body}"
    if unit == "days" and amount == 0:
        return f"Today is {body}"
    return body


# ---------------------------------------------------------------------------
# Tool schemas — JSON Schema, Ollama / OpenAI function-calling shape.
# The model sees exactly these definitions; Python validates
# against exactly these definitions. One source of truth.
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict] = [
    {
        "type": "function",
        "function": {
            "name": "get_datetime",
            "description": (
                "The current date and time in America/Bogota. Use it "
                "whenever the user asks what day, date, or time it is "
                "right now. Never guess the date — call this."),
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string", "enum": ["en", "es"],
                        "description": "Reply language: 'es' for Spanish, 'en' for English."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "date_shift",
            "description": (
                "A date shifted from a base date by an amount in days, "
                "weeks, months, or years. Use it for relative dates: "
                "tomorrow/mañana (+1 day), yesterday/ayer (-1 day), "
                "'in 80 days' (+80 days), '32 years ago' (-32 years), "
                "'next month' (+1 month). Amount may be negative. "
                "Leap years and month ends are handled (Feb 29 + 1 "
                "year is Feb 28). Do NOT compute dates yourself — "
                "always call this tool."),
            "parameters": {
                "type": "object",
                "properties": {
                    "unit": {
                        "type": "string",
                        "enum": ["days", "weeks", "months", "years"],
                        "description": "The unit to shift by."},
                    "amount": {
                        "type": "integer", "minimum": -100000,
                        "maximum": 100000,
                        "description": "Signed amount: +1 is one unit in the future, -32 is 32 units in the past."},
                    "base_date": {
                        "type": "string",
                        "pattern": r"^\d{4}-\d{2}-\d{2}$",
                        "description": "Optional base date as YYYY-MM-DD. Omit it to start from today."},
                    "language": {
                        "type": "string", "enum": ["en", "es"],
                        "description": "Reply language: 'es' for Spanish, 'en' for English."},
                },
                "required": ["unit", "amount"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_math",
            "description": (
                "Solve or calculate a maths expression: equations, "
                "derivatives, integrals, limits, arithmetic. Give the "
                "expression as the user wrote it, e.g. "
                "'x^2 - 4 = 0' or 'derivative of x^3'."),
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string", "minLength": 1,
                        "description": "The maths expression to solve."},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ask_wikipedia",
            "description": (
                "A fact from Wikipedia: search for a topic and return "
                "a short summary with real sources. Use it when the "
                "user asks what something is, who someone is, or how "
                "something works. Give the topic in English when you "
                "know it (velocidad is velocity)."),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string", "minLength": 1,
                        "description": "The topic to look up."},
                    "language": {
                        "type": "string", "enum": ["en", "es"],
                        "description": "Wikipedia edition to try first: 'es' for Spanish questions, 'en' for English."},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_formula",
            "description": (
                "A physics or maths formula from the curated database: "
                "velocity, acceleration, force, energy, momentum, "
                "power, Ohm's law, quadratic formula, Pythagoras, "
                "and more. Give the topic in English (velocidad is "
                "velocity, fuerza is force). A bare topic like "
                "'velocity' usually means the user wants its formula."),
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string", "minLength": 1,
                        "description": "The formula topic, in English."},
                },
                "required": ["topic"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the web for anything (Bing, free, no "
                "key). Use it when you do not know something, or "
                "when Wikipedia or the formula database returned "
                "nothing — research BEFORE answering 'I don't know'. "
                "Returns the top results with titles, snippets, and "
                "URLs: say what you found and cite the source. "
                "Results are text to compose from, never code."),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", "minLength": 1,
                        "description": "The search query, e.g. 'triple integral formula'."},
                    "max_results": {
                        "type": "integer", "minimum": 1, "maximum": 10,
                        "description": "How many results to return (default 5)."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "translate",
            "description": (
                "Translate text between languages. Give the text and "
                "the target language name, e.g. 'Spanish' or 'English'."),
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string", "minLength": 1,
                        "description": "The text to translate."},
                    "target_language": {
                        "type": "string", "minLength": 1,
                        "description": "The language to translate into."},
                    "source_language": {
                        "type": "string", "minLength": 1,
                        "description": "Optional: the language the text is in (e.g. 'Spanish'). Omit it to auto-detect from the text."},
                },
                "required": ["text", "target_language"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_capabilities",
            "description": (
                "What Salvino can do: its functions and commands. Use "
                "it when the user asks what you can do, what your "
                "functions are, or how to use you."),
            "parameters": {
                "type": "object",
                "properties": {
                    "language": {
                        "type": "string", "enum": ["en", "es"],
                        "description": "Reply language: 'es' for Spanish, 'en' for English."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_memory",
            "description": (
                "What Salvino remembers about the user: personal facts "
                "the user explicitly gave (name, studies, likes). Use "
                "it when the user asks what you remember or when a "
                "fact about them is relevant to the answer. Give a "
                "key to fetch one fact, or omit it for all facts."),
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {
                        "type": "string", "minLength": 1,
                        "description": "Optional fact key, e.g. 'name' or 'likes'."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": (
                "Search Salvino's episodic memory (the daily log "
                "of past sessions) by meaning, falling back to "
                "keyword search. Use it when the user asks about "
                "the shared past: 'what did we decide about…', "
                "'remember when…', '¿qué decidimos…?', 'te "
                "acuerdas…'. Returns dated episode summaries; "
                "answer from them and cite the date. If it finds "
                "nothing, say you do not remember — never invent "
                "a past conversation."),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", "minLength": 1,
                        "description": "What to recall, e.g. 'web search provider decision'."},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": (
                "Remember a personal fact about the user. ONLY call "
                "this when the user EXPLICITLY asked to be remembered "
                "('recuerda que…', 'remember that…', 'remember this') "
                "or just confirmed a save you offered. NEVER call it "
                "for a fact you merely inferred from conversation — "
                "if the user did not ask, ask them first. The call "
                "will be rejected without explicit authorisation."),
            "parameters": {
                "type": "object",
                "properties": {
                    "fact": {
                        "type": "string", "minLength": 1,
                        "description": "The fact to remember, as the user stated it."},
                },
                "required": ["fact"],
            },
        },
    },
]

# The only tools that may ever run. Anything else is rejected.
AUTHORIZED_TOOLS = {s["function"]["name"] for s in TOOL_SCHEMAS}

_SCHEMA_BY_NAME = {s["function"]["name"]: s["function"]["parameters"]
                   for s in TOOL_SCHEMAS}


# ---------------------------------------------------------------------------
# Strict argument validation
# ---------------------------------------------------------------------------

def _type_ok(value, schema_type: str) -> bool:
    """JSON-Schema type check. bool is NOT an integer here."""
    if schema_type == "string":
        return isinstance(value, str)
    if schema_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if schema_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type == "boolean":
        return isinstance(value, bool)
    if schema_type == "array":
        return isinstance(value, list)
    if schema_type == "object":
        return isinstance(value, dict)
    return False


def validate_arguments(tool_name: str, args) -> tuple[bool, dict | None, str]:
    """Strictly validate *args* for *tool_name* against its schema.

    Returns ``(ok, cleaned_args, error)``. ``cleaned_args`` is the
    validated argument dict (unknown properties stripped — there
    are none, because any unknown property is an error, not a
    warning). A rejected call is never executed.
    """
    if tool_name not in AUTHORIZED_TOOLS:
        return False, None, f"Unknown tool '{tool_name}' — not authorized."
    if not isinstance(args, dict):
        return False, None, (
            f"Arguments for '{tool_name}' must be a JSON object, "
            f"got {type(args).__name__}.")
    schema = _SCHEMA_BY_NAME[tool_name]
    props = schema.get("properties", {})
    required = schema.get("required", [])
    for key in args:
        if key not in props:
            return False, None, (
                f"Unknown argument '{key}' for '{tool_name}'.")
    for key in required:
        if key not in args:
            return False, None, (
                f"Missing required argument '{key}' for '{tool_name}'.")
    for key, value in args.items():
        prop = props[key]
        if not _type_ok(value, prop.get("type", "string")):
            return False, None, (
                f"Argument '{key}' for '{tool_name}' must be "
                f"{prop.get('type')}, got {type(value).__name__}.")
        if prop.get("type") == "string" and "minLength" in prop \
                and len(value) < prop["minLength"]:
            return False, None, (
                f"Argument '{key}' for '{tool_name}' must not be empty.")
        if "enum" in prop and value not in prop["enum"]:
            return False, None, (
                f"Argument '{key}' for '{tool_name}' must be one of "
                f"{prop['enum']}, got {value!r}.")
        if prop.get("type") == "integer":
            if "minimum" in prop and value < prop["minimum"]:
                return False, None, (
                    f"Argument '{key}' for '{tool_name}' is below "
                    f"the minimum {prop['minimum']}.")
            if "maximum" in prop and value > prop["maximum"]:
                return False, None, (
                    f"Argument '{key}' for '{tool_name}' is above "
                    f"the maximum {prop['maximum']}.")
        if "pattern" in prop and isinstance(value, str):
            if not re.match(prop["pattern"], value):
                return False, None, (
                    f"Argument '{key}' for '{tool_name}' does not "
                    f"match the required format {prop['pattern']!r}.")
    return True, dict(args), ""


# ---------------------------------------------------------------------------
# Execution — the executor holds the real implementations.
# ---------------------------------------------------------------------------

class ToolExecutor:
    """Runs validated tools. Built by the agent with the real
    implementations; tests build it with fakes.

    ``handlers`` maps tool name -> callable(args_dict) returning
    ``{"found", "kind", "hud", "detail", "source_url"}``.
    ``memory_save_authorized`` is False unless the user
    explicitly asked to remember something (see agent.py) — the
    ``save_memory`` gate lives here, not in the model, so no
    prompt wording can bypass it.
    """

    def __init__(self, handlers: dict | None = None,
                 language: str = "en",
                 memory_save_authorized: bool = False,
                 now=None) -> None:
        self.handlers = dict(handlers or {})
        self.language = language
        self.memory_save_authorized = memory_save_authorized
        self._now = now  # injectable clock for tests

    def _now_bogota(self) -> datetime:
        return self._now or now_bogota()

    def execute(self, tool_name: str, args) -> dict:
        """Validate, then run *one* authorized tool.

        Never raises for a bad call: a rejected or failed tool
        returns ``found: False`` with an honest error, and the
        brain can tell the model (or fall back) instead of
        crashing. The return shape is the same one the agent's
        pipelines already use.
        """
        ok, cleaned, error = validate_arguments(tool_name, args)
        if not ok:
            return {"found": False, "kind": "tool_error", "hud": error,
                    "detail": error, "source_url": ""}
        if tool_name == "save_memory" and not self.memory_save_authorized:
            error = ("Not authorized to save that yet — I only store "
                     "something when you explicitly ask me to remember "
                     "it. Ask the user first.")
            return {"found": False, "kind": "tool_error", "hud": error,
                    "detail": error, "source_url": ""}
        if tool_name in ("get_datetime", "date_shift"):
            return self._execute_datetime(tool_name, cleaned)
        handler = self.handlers.get(tool_name)
        if handler is None:
            return {"found": False, "kind": "tool_error",
                    "hud": f"Tool '{tool_name}' has no implementation.",
                    "detail": f"Tool '{tool_name}' is authorized but "
                              "has no implementation wired in.",
                    "source_url": ""}
        try:
            result = handler(cleaned)
        except Exception as exc:  # a tool must never crash Salvino
            return {"found": False, "kind": "tool_error",
                    "hud": f"The {tool_name} tool failed.",
                    "detail": f"The {tool_name} tool failed: {exc}.",
                    "source_url": ""}
        if not isinstance(result, dict):
            return {"found": False, "kind": "tool_error",
                    "hud": f"The {tool_name} tool returned bad data.",
                    "detail": "Tool returned a non-dict result.",
                    "source_url": ""}
        result.setdefault("found", True)
        result.setdefault("kind", tool_name)
        result.setdefault("hud", result.get("detail", ""))
        result.setdefault("detail", result.get("hud", ""))
        result.setdefault("source_url", "")
        return result

    # -- date/time tools (implemented here: pure computation) ----------
    def _execute_datetime(self, tool_name: str, args: dict) -> dict:
        lang = args.get("language") or self.language
        now = self._now_bogota()
        if tool_name == "get_datetime":
            if lang == "es":
                from language import format_date
                hud = f"{format_date(now, 'es')} — {format_time(now, 'es')}"
            else:
                from language import format_date
                hud = f"{format_date(now, 'en')} — {format_time(now, 'en')}"
            return {"found": True, "kind": "datetime", "hud": hud,
                    "detail": hud, "source_url": ""}
        # date_shift — compute, never guess.
        unit = args["unit"]
        amount = args["amount"]
        base = now
        if args.get("base_date"):
            try:
                y, m, d = (int(p) for p in args["base_date"].split("-"))
                base = base.replace(year=y, month=m, day=d)
            except ValueError:
                return {"found": False, "kind": "tool_error",
                        "hud": "That base date is not a real date.",
                        "detail": f"That base date is not a real date: "
                                  f"{args['base_date']!r} is not a valid "
                                  "calendar date.",
                        "source_url": ""}
        try:
            target = shift_date(base, unit, amount)
        except (ValueError, OverflowError) as exc:
            return {"found": False, "kind": "tool_error",
                    "hud": "That date shift is not possible.",
                    "detail": f"Date shift failed: {exc}.",
                    "source_url": ""}
        hud = format_shifted_date(target, lang, unit, amount)
        base_label = format_shifted_date(base, lang, "days", 0) \
            if unit == "days" else None
        detail = hud
        if base_label:
            detail = f"{base_label}\n{hud}"
        else:
            from language import format_date
            detail = (f"{format_date(base, lang)}\n"
                      f"{amount:+d} {unit} → {hud}")
        return {"found": True, "kind": "date", "hud": hud,
                "detail": detail, "source_url": ""}


def tool_result_to_text(result: dict) -> str:
    """A tool result as the ``tool`` role message content: JSON,
    so the model can read the fields (hud, detail, source) and
    compose the final answer from real data."""
    return json.dumps({
        "found": bool(result.get("found")),
        "hud": result.get("hud", ""),
        "detail": result.get("detail", ""),
        "source_url": result.get("source_url", ""),
    }, ensure_ascii=False)
