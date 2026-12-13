"""Personal memory for Salvino — Phase 1.5.

Concept: a glasses assistant that forgets you every time you
take it off is a tool, not a companion. Salvino therefore keeps
a small, honest memory file — only facts David actually gave it.

Rules (the builder compass: show your work, human in charge):
- Seed ONLY with what David gave in this project: his name is
  David, he studies Systems Engineering, he is building these
  glasses. Nothing else is assumed.
- ``remember`` stores exactly what David said, with the key it
  was stored under, so he can see it and correct it.
- Nothing is ever invented: if Salvino does not know something
  about David, it says so.
- The file is plain JSON at ``data/memory.json`` — David can
  read it, edit it, or delete it any time. No hidden state.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

DEFAULT_FACTS = [
    {"key": "name", "value": "David",
     "text": "Your name is David."},
    {"key": "studies", "value": "Systems Engineering",
     "text": "You study Systems Engineering."},
    {"key": "project", "value": "building these AR glasses",
     "text": "You are building these AR smart glasses (Salvino)."},
]


class PersonalMemory:
    """Small persisted fact store. One fact per key."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else Path("data/memory.json")
        self.facts: list[dict] = []
        self.load()

    # -- persistence --------------------------------------------------------
    def load(self) -> None:
        try:
            if self.path.exists():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                facts = data.get("facts", [])
                if facts:
                    self.facts = facts
                    return
        except (ValueError, OSError):
            pass
        self.facts = [dict(f) for f in DEFAULT_FACTS]
        self.save()

    def save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"facts": self.facts}, indent=2),
                                 encoding="utf-8")
        except OSError:
            pass  # memory is a convenience, never a crash

    # -- access ---------------------------------------------------------------
    def get(self, key: str) -> str | None:
        for fact in self.facts:
            if fact.get("key") == key:
                return fact.get("value")
        return None

    def summary(self) -> str:
        """One line per fact, in plain language."""
        return "\n".join(f"- {f['text']}" for f in self.facts)

    # -- remembering ------------------------------------------------------------
    def remember(self, text: str) -> dict:
        """Store a fact from free text like 'remember that I like jazz'.

        Returns the stored fact dict. Key extraction is deliberately
        simple and visible: 'I like X' -> key 'likes', 'my favourite
        X is Y' -> key X, 'my name is X' -> key 'name', 'I am ...' ->
        key 'about'. Anything else is stored verbatim under 'note'.
        """
        raw = text.strip()
        low = raw.lower()
        # Strip a leading "remember (that)".
        body = re.sub(r"^remember (that )?|^remember:?\s*", "", low).strip()
        key, value = "note", raw
        m = re.match(r"i like (.+)$", body)
        if m:
            key, value = "likes", m.group(1).strip()
        elif m := re.match(r"my (?:favourite|favorite) (.+?) is (.+)$", body):
            key, value = f"favourite {m.group(1).strip()}", m.group(2).strip()
        elif m := re.match(r"my name is (.+)$", body):
            key, value = "name", m.group(1).strip()
        elif m := re.match(r"i am (?:a |an )?(.+)$", body):
            key, value = "about", m.group(1).strip()
        elif m := re.match(r"i (?:live in|live at) (.+)$", body):
            key, value = "lives in", m.group(1).strip()
        elif m := re.match(r"my (.+?) is (.+)$", body):
            key, value = m.group(1).strip(), m.group(2).strip()
        fact = {"key": key, "value": value, "text": raw}
        # One fact per key: replace, don't duplicate.
        self.facts = [f for f in self.facts if f.get("key") != key]
        self.facts.append(fact)
        self.save()
        return fact
