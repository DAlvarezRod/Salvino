"""Learn from misses — Salvino's training loop, Phase 3.

Concept: a reasoning brain that never learns from its mistakes
is just a fancier keyword list. Every input Salvino cannot
understand (Unknown, or classified below the confidence
threshold) is logged to ``data/missed.json`` with what it
predicted and how confident it was. David can then *teach* it:

    missed                      -> show the last 5 misses
    teach <input> -> <intent>   -> add <input> as a training
                                   example for <intent> and
                                   retrain the classifier in-session

Teaching appends a real example to ``data/intents.json`` — the
classifier improves because its training data grew, not because
someone hardcoded one more ``if``. That is the difference between
training and patching, and it is the whole point of Phase 3.

Nothing here sends data anywhere: misses and examples live in
plain local JSON, readable by David.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

MISSED_PATH = Path("data/missed.json")
MAX_MISSES = 50


class MissedLog:
    """Log of inputs Salvino could not understand, persisted as JSON."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else MISSED_PATH
        self.misses: list[dict] = []
        self.load()

    def load(self) -> None:
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                # Accept both the normal {"misses": [...]} shape and a
                # bare list (e.g. hand-edited); anything else starts
                # empty instead of crashing the agent.
                items = data.get("misses", []) if isinstance(data, dict) \
                    else data if isinstance(data, list) else []
                if isinstance(items, list):
                    self.misses = items[-MAX_MISSES:]
                    return
        except (ValueError, OSError):
            pass
        self.misses = []

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"misses": self.misses}, indent=2),
                encoding="utf-8")
        except OSError:
            pass  # a log is a convenience, never a crash

    def log(self, text: str, predicted_intent: str = "unknown",
            confidence: float = 0.0) -> dict:
        """Record one miss. Returns the record."""
        record = {
            "input": (text or "")[:300],
            "predicted_intent": predicted_intent,
            "confidence": round(float(confidence), 3),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        self.misses.append(record)
        self.misses = self.misses[-MAX_MISSES:]
        self.save()
        return record

    def recent(self, n: int = 5) -> list[dict]:
        """Last *n* misses, most recent first."""
        return list(reversed(self.misses[-n:]))

    def count(self) -> int:
        return len(self.misses)


def parse_teach(text: str) -> tuple[str, str] | None:
    """Parse ``teach <input> -> <intent>``.

    Returns ``(input, intent)`` or None when the form is wrong.
    The arrow must be present — without it Salvino cannot know
    which part is the example and which is the intent.
    """
    if "->" not in text:
        return None
    left, right = text.split("->", 1)
    example = left.strip()
    intent = right.strip().lower()
    if not example or not intent:
        return None
    return example, intent


def teach(classifier, example: str, intent: str) -> dict:
    """Teach *classifier* one example.

    Returns ``{"ok", "intent", "example", "detail"}``. ``ok`` is
    False when the intent does not exist — Salvino reports the
    known intents instead of inventing one.
    """
    if intent not in classifier.data:
        known = ", ".join(sorted(classifier.data))
        return {"ok": False, "intent": intent, "example": example,
                "detail": f"Unknown intent '{intent}'. Known intents: {known}."}
    added = classifier.add_example(intent, example)
    if not added:
        return {"ok": False, "intent": intent, "example": example,
                "detail": "Could not save that example."}
    check = classifier.classify(example)
    return {"ok": True, "intent": intent, "example": example,
            "detail": f"Learned: '{example}' -> {intent}. "
                      f"It now classifies as {check['intent']} "
                      f"(confidence {check['confidence']})."}
