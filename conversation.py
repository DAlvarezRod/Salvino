"""Conversation memory for Salvino — Phase 2.

Concept: a follow-up ("and what about its derivative?",
"why?") only makes sense if the agent remembers the last few
turns. This module keeps the last 8 exchanges (user + Salvino)
in memory and in plain JSON at ``data/conversation.json``, so
David can read it, and so the LLM brain can use it as context.

Context-preservation strategy (Phase 5 v2, stated exactly):
- The last 8 full exchanges are kept (16 messages when sent to
  the LLM). Older exchanges are dropped — the brain never sees
  them, and they are not kept on disk either.
- Only the question and Salvino's short answer are kept
  (no keys, no secrets, no full DETAIL blocks).
- A duplicate consecutive exchange (same user text + same
  assistant text as the last one) is not recorded twice — a
  retry or a repeated line must not eat context or confuse the
  model about what happened.
- Persistent personal facts live in memory.py, NOT here:
  this file is temporal context (what we just talked about),
  memory.py is durable knowledge (who David is). The brain
  receives both, separately, so a fact is never lost when the
  conversation window slides.
"""

from __future__ import annotations

import json
from pathlib import Path

MAX_EXCHANGES = 8


class ConversationMemory:
    """Last-N exchanges, persisted as plain JSON."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else Path("data/conversation.json")
        self.exchanges: list[dict] = []
        self.load()

    def load(self) -> None:
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                items = data.get("exchanges", [])
                if isinstance(items, list):
                    self.exchanges = items[-MAX_EXCHANGES:]
                    return
        except (ValueError, OSError):
            pass
        self.exchanges = []

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"exchanges": self.exchanges}, indent=2),
                encoding="utf-8")
        except OSError:
            pass  # conversation memory is a convenience, never a crash

    def record(self, question: str, answer: str) -> None:
        """Append one exchange (user question + Salvino answer).

        A duplicate of the immediately previous exchange is not
        recorded again — the history must reflect the conversation,
        not the number of times a line was retried.
        """
        q = (question or "")[:500]
        a = (answer or "")[:500]
        if self.exchanges and self.exchanges[-1].get("user") == q \
                and self.exchanges[-1].get("assistant") == a:
            return
        self.exchanges.append({"user": q, "assistant": a})
        self.exchanges = self.exchanges[-MAX_EXCHANGES:]
        self.save()

    def history(self) -> list[dict]:
        """History in LLM message format: user/assistant turns."""
        out: list[dict] = []
        for ex in self.exchanges:
            out.append({"role": "user", "content": ex["user"]})
            out.append({"role": "assistant", "content": ex["assistant"]})
        return out

    def last_user(self) -> str | None:
        return self.exchanges[-1]["user"] if self.exchanges else None
