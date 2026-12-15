"""Personal memory for Salvino — Phase 9: memory that compounds.

Phase 1.5 memory was a small JSON fact file. Phase 9 gives
Salvino three layers, all in ONE SQLite file David owns
(``data/salvino.db``, gitignored — personal data never enters
the public repo):

1. **Profile** — standing facts (name, studies, project, plus
   anything David explicitly asked to remember). The Phase 1.5
   ``data/memory.json`` facts migrate into the ``profile``
   table on first run; the JSON file is kept and kept in sync
   as a human-readable backup, never deleted. After migration
   the database is authoritative.
2. **Episodes** — a daily log of what happened. On session exit
   (and on the ``save today`` command) the session's exchanges
   are summarized into one episode: the daily tier writes the
   summary when one is available, otherwise a deterministic
   extractive fallback (first/last topics) — labelled as such,
   never dressed up as understanding. Automatic, but visible
   (``memory`` command) and deletable (``forget <text>``).
3. **Semantic recall** — episodes are embedded on save (Gemini
   embeddings, ``llm.GeminiEmbedder``) and searched by cosine
   similarity. If embedding is unavailable or fails, recall
   falls back to keyword/TF-IDF over the episode text and
   SAYS which method answered. Honest, like everything else.

Rules that do not change (builder compass: human in charge):

- Profile facts are saved ONLY on explicit request
  ("recuerda que…", "remember that…") — the gate lives in
  ``tools.ToolExecutor`` / ``agent._explicit_memory_request``,
  not in a prompt. Episodes are the one automatic write, and
  they are visible and deletable.
- Nothing is invented: no matching memory means Salvino says
  it does not remember, it does not confabulate a past.
- Memory never goes to NVIDIA/Nemotron (free tier logs
  inputs/outputs). Routing enforces this in ``brain.py``;
  recall questions route ``personal`` (Gemini/local only).
- Memory is a convenience, never a crash: every store
  operation degrades to the in-memory facts / an honest
  "could not save" instead of raising.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_FACTS = [
    {"key": "name", "value": "David",
     "text": "Your name is David."},
    {"key": "studies", "value": "Systems Engineering",
     "text": "You study Systems Engineering."},
    {"key": "project", "value": "building these AR glasses",
     "text": "You are building these AR smart glasses (Salvino)."},
]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS profile (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    text TEXT NOT NULL DEFAULT '',
    updated TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS episodes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,
    summary TEXT NOT NULL,
    created TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS episode_embeddings (
    episode_id INTEGER PRIMARY KEY
        REFERENCES episodes(id) ON DELETE CASCADE,
    vector TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT ''
);
"""

_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for",
    "is", "are", "was", "were", "what", "when", "did", "do", "we",
    "i", "you", "me", "my", "about", "that", "it", "this", "with",
    "el", "la", "los", "las", "un", "una", "de", "en", "y", "o",
    "que", "qué", "es", "son", "fue", "cuando", "cuándo", "me",
    "te", "se", "lo", "mi", "sobre", "con", "por", "para",
    "decidimos", "decided", "decide", "remember", "recuerdas",
    "acuerdas", "hablamos", "talked",
}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _tokens(text: str) -> list[str]:
    """Accent-folded content tokens for keyword recall."""
    folded = unicodedata.normalize("NFKD", (text or "").lower())
    folded = "".join(c for c in folded
                     if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9]+", folded)
            if len(t) > 2 and t not in _STOPWORDS]


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def extractive_summary(exchanges: list[dict]) -> str:
    """Deterministic episode summary when no daily tier can
    write one: the topics asked about, first to last. Honest
    bookkeeping, not understanding — and labelled that way."""
    topics = []
    for ex in exchanges:
        q = " ".join(str(ex.get("user") or "").split()).strip(" ?¿")
        if q and q.lower() not in [t.lower() for t in topics]:
            topics.append(q[:90])
    if not topics:
        return ""
    if len(topics) == 1:
        return f"Talked about: {topics[0]}."
    shown = "; ".join(topics[:4])
    extra = (f" (+{len(topics) - 4} more topics)"
             if len(topics) > 4 else "")
    return f"Talked about: {shown}{extra}."


class PersonalMemory:
    """Profile + episodes + recall, backed by SQLite.

    ``path`` keeps the Phase 1.5 meaning (the JSON fact file,
    default ``data/memory.json``); the database lives beside it
    as ``salvino.db`` unless ``db_path`` says otherwise. A
    ``path`` ending in ``.db`` is taken as the database, with
    ``memory.json`` beside it. ``embedder`` is any object with
    ``available()`` and ``embed(text) -> list[float] | None``
    (tests inject a fake; default is ``llm.GeminiEmbedder``,
    built lazily so importing memory never needs a key).
    """

    def __init__(self, path: str | Path | None = None,
                 db_path: str | Path | None = None,
                 embedder=None) -> None:
        if path and str(path).endswith(".db"):
            self.db_path = Path(path)
            self.path = self.db_path.with_name("memory.json")
        else:
            self.path = Path(path) if path else Path("data/memory.json")
            self.db_path = (Path(db_path) if db_path
                            else self.path.with_name("salvino.db"))
        self._embedder = embedder
        self.facts: list[dict] = []
        self.load()

    # -- store plumbing ---------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.executescript(_SCHEMA)
        return conn

    @property
    def embedder(self):
        if self._embedder is None:
            from llm import GeminiEmbedder
            self._embedder = GeminiEmbedder()
        return self._embedder

    def _embed(self, text: str) -> list[float] | None:
        """Embedding vector, or None (unavailable/failed — the
        caller falls back to keyword recall, honestly)."""
        try:
            emb = self.embedder
            if emb is None or not emb.available():
                return None
            vector = emb.embed(text)
        except Exception:
            return None
        if isinstance(vector, (list, tuple)) and vector and \
                all(isinstance(x, (int, float)) for x in vector):
            return [float(x) for x in vector]
        return None

    # -- persistence / migration -------------------------------------------
    def load(self) -> None:
        """Profile from SQLite; migrate memory.json on first run."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT key, value, text FROM profile "
                    "ORDER BY rowid").fetchall()
                if rows:
                    self.facts = [
                        {"key": r["key"], "value": r["value"],
                         "text": r["text"] or
                         f"{r['key']}: {r['value']}"}
                        for r in rows]
                    return
                # First run: migrate the JSON facts (or seeds).
                facts = self._read_json_facts() or \
                    [dict(f) for f in DEFAULT_FACTS]
                now = _now_iso()
                conn.executemany(
                    "INSERT OR REPLACE INTO profile "
                    "(key, value, text, updated) VALUES (?, ?, ?, ?)",
                    [(f["key"], f["value"], f.get("text", ""), now)
                     for f in facts])
                conn.commit()
                self.facts = facts
        except (sqlite3.Error, OSError):
            # Store unavailable: behave like Phase 1.5 (JSON only).
            self.facts = self._read_json_facts() or \
                [dict(f) for f in DEFAULT_FACTS]
        self.save()

    def _read_json_facts(self) -> list[dict] | None:
        try:
            if self.path.exists():
                data = json.loads(
                    self.path.read_text(encoding="utf-8"))
                facts = data.get("facts", [])
                if facts:
                    return facts
        except (ValueError, OSError):
            pass
        return None

    def save(self) -> None:
        """Keep memory.json in sync as the readable backup.
        The JSON file is never deleted (Phase 9 migration rule)."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps({"facts": self.facts}, indent=2,
                           ensure_ascii=False),
                encoding="utf-8")
        except OSError:
            pass  # memory is a convenience, never a crash

    # -- profile access -------------------------------------------------------
    def get(self, key: str) -> str | None:
        for fact in self.facts:
            if fact.get("key") == key:
                return fact.get("value")
        return None

    def summary(self) -> str:
        """One line per profile fact, in plain language."""
        return "\n".join(f"- {f['text']}" for f in self.facts)

    def set_profile(self, key: str, value: str,
                    text: str = "") -> dict:
        """Upsert one profile fact (explicit saves + eval seeds)."""
        fact = {"key": key, "value": value,
                "text": text or f"{key}: {value}"}
        self.facts = [f for f in self.facts
                      if f.get("key") != key]
        self.facts.append(fact)
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO profile (key, value, text, updated) "
                    "VALUES (?, ?, ?, ?) ON CONFLICT(key) DO UPDATE "
                    "SET value=excluded.value, text=excluded.text, "
                    "updated=excluded.updated",
                    (key, value, fact["text"], _now_iso()))
                conn.commit()
        except (sqlite3.Error, OSError):
            pass
        self.save()
        return fact

    def remember(self, text: str) -> dict:
        """Store a fact from free text like 'remember that I like jazz'.

        Returns the stored fact dict. Key extraction is deliberately
        simple and visible: 'I like X' -> key 'likes', 'my favourite
        X is Y' -> key X, 'my name is X' -> key 'name', 'I am ...' ->
        key 'about'. Anything else is stored verbatim under 'note'.
        Only ever called behind the explicit-request gate.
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
        return self.set_profile(key, value, raw)

    # -- episodes ---------------------------------------------------------------
    def add_episode(self, summary: str,
                    date: str | None = None) -> dict | None:
        """Store one episode (+ its embedding when available)."""
        summary = " ".join((summary or "").split()).strip()
        if not summary:
            return None
        day = date or datetime.now().date().isoformat()
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    "INSERT INTO episodes (date, summary, created) "
                    "VALUES (?, ?, ?)",
                    (day, summary, _now_iso()))
                episode_id = cur.lastrowid
                conn.commit()
        except (sqlite3.Error, OSError):
            return None
        vector = self._embed(summary)
        if vector:
            try:
                with self._connect() as conn:
                    conn.execute(
                        "INSERT OR REPLACE INTO episode_embeddings "
                        "(episode_id, vector, model) VALUES (?, ?, ?)",
                        (episode_id, json.dumps(vector),
                         getattr(self.embedder, "model", "") or ""))
                    conn.commit()
            except (sqlite3.Error, OSError):
                pass  # keyword recall still works without it
        return {"id": episode_id, "date": day, "summary": summary,
                "embedded": bool(vector)}

    def episodes(self, limit: int = 10) -> list[dict]:
        """Most recent episodes, newest first."""
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT id, date, summary FROM episodes "
                    "ORDER BY date DESC, id DESC LIMIT ?",
                    (int(limit),)).fetchall()
            return [dict(r) for r in rows]
        except (sqlite3.Error, OSError):
            return []

    def _all_episodes(self) -> list[dict]:
        try:
            with self._connect() as conn:
                rows = conn.execute(
                    "SELECT e.id, e.date, e.summary, x.vector "
                    "FROM episodes e LEFT JOIN episode_embeddings x "
                    "ON x.episode_id = e.id ORDER BY e.id").fetchall()
            out = []
            for r in rows:
                vector = None
                if r["vector"]:
                    try:
                        vector = json.loads(r["vector"])
                    except ValueError:
                        vector = None
                out.append({"id": r["id"], "date": r["date"],
                            "summary": r["summary"],
                            "vector": vector})
            return out
        except (sqlite3.Error, OSError):
            return []

    # -- recall ------------------------------------------------------------------
    def recall(self, query: str, limit: int = 3) -> dict:
        """Search episodes by meaning, else by keyword.

        Returns {"method": "semantic"|"keyword"|"none",
        "results": [{id, date, summary, score}]}. Semantic needs
        a query embedding AND embedded episodes; anything missing
        falls back to TF-IDF keyword ranking. Scores below a
        small floor are dropped — no match is an honest answer,
        not a forced one.
        """
        episodes = self._all_episodes()
        if not episodes:
            return {"method": "none", "results": []}
        query_vector = self._embed(query)
        embedded = [e for e in episodes if e["vector"]]
        if query_vector and embedded:
            scored = [(e, _cosine(query_vector, e["vector"]))
                      for e in embedded]
            scored = [(e, s) for e, s in scored if s >= 0.25]
            scored.sort(key=lambda pair: -pair[1])
            return {"method": "semantic",
                    "results": [self._recall_row(e, s)
                                for e, s in scored[:limit]]}
        # Keyword / TF-IDF fallback.
        q_tokens = _tokens(query)
        if not q_tokens:
            return {"method": "keyword", "results": []}
        doc_tokens = [_tokens(e["summary"]) for e in episodes]
        n_docs = len(episodes)
        df = Counter()
        for toks in doc_tokens:
            df.update(set(toks))
        idf = {t: math.log((n_docs + 1) / (df.get(t, 0) + 1)) + 1.0
               for t in set(q_tokens)}
        q_vec = {t: idf[t] for t in q_tokens}
        scored = []
        for episode, toks in zip(episodes, doc_tokens):
            if not toks:
                continue
            tf = Counter(toks)
            d_vec = {t: (tf[t] / len(toks)) *
                     (math.log((n_docs + 1) / (df.get(t, 0) + 1))
                      + 1.0)
                     for t in tf}
            terms = set(q_vec) & set(d_vec)
            if not terms:
                continue
            dot = sum(q_vec[t] * d_vec[t] for t in terms)
            norm = (math.sqrt(sum(v * v for v in q_vec.values())) *
                    math.sqrt(sum(v * v for v in d_vec.values())))
            score = dot / norm if norm else 0.0
            if score > 0:
                scored.append((episode, score))
        scored.sort(key=lambda pair: -pair[1])
        return {"method": "keyword",
                "results": [self._recall_row(e, s)
                            for e, s in scored[:limit]]}

    @staticmethod
    def _recall_row(episode: dict, score: float) -> dict:
        return {"id": episode["id"], "date": episode["date"],
                "summary": episode["summary"],
                "score": round(float(score), 3)}

    def recall_context(self, query: str, limit: int = 3) -> str:
        """Recalled episodes as brain-context lines ('' if none)."""
        found = self.recall(query, limit=limit)
        if not found["results"]:
            return ""
        lines = [f"- [{r['date']}] {r['summary']}"
                 for r in found["results"]]
        return ("Relevant memories from past days "
                f"(found by {found['method']} recall — use them, "
                "cite the date, invent nothing beyond them):\n"
                + "\n".join(lines))

    def context_for(self, query: str) -> str:
        """Profile + recalled episodes: the memory block the
        brain receives on personal/daily routes (never hard)."""
        parts = [self.summary()]
        recalled = self.recall_context(query)
        if recalled:
            parts.append(recalled)
        return "\n".join(p for p in parts if p)

    # -- listing / forgetting ------------------------------------------------------
    def describe(self, episode_limit: int = 7) -> str:
        """Everything Salvino remembers, for the `memory` command."""
        lines = ["Profile (standing facts):", self.summary()
                 or "- (none)"]
        recent = self.episodes(limit=episode_limit)
        lines.append("")
        lines.append("Recent episodes (daily log):")
        if recent:
            lines += [f"- [{e['date']}] {e['summary']}"
                      for e in recent]
        else:
            lines.append("- (none yet — episodes are saved when "
                         "a session ends, or with 'save today')")
        lines.append("")
        lines.append("Forget something with: forget <text>")
        return "\n".join(lines)

    def _forget_matches(self, text: str) -> dict:
        """What ``forget(text)`` WOULD delete — no deletion yet.
        Matching is visible and literal: a profile fact matches
        when the text appears in its key/value/text; an episode
        when it appears in the summary (accent/case-insensitive).
        """
        needle = " ".join((text or "").split()).strip()
        result = {"profile": [], "episodes": []}
        if not needle:
            return result
        folded = " ".join(_tokens(needle)) or needle.lower()

        def matches(haystack: str) -> bool:
            hay = " ".join(_tokens(haystack))
            return folded in hay or needle.lower() in \
                (haystack or "").lower()

        for fact in self.facts:
            blob = f"{fact.get('key', '')} {fact.get('value', '')} " \
                   f"{fact.get('text', '')}"
            if matches(blob):
                result["profile"].append(dict(fact))
        result["episodes"] = [
            {"id": e["id"], "date": e["date"],
             "summary": e["summary"]}
            for e in self._all_episodes()
            if matches(e["summary"])]
        return result

    def preview_forget(self, text: str) -> dict:
        """Matches for a forget, shown for confirmation first."""
        return self._forget_matches(text)

    def forget(self, text: str) -> dict:
        """Delete profile entries / episodes matching *text*.

        Returns what was deleted so the caller can list it.
        The agent shows ``preview_forget`` and asks for
        confirmation before calling this — deletion is the
        user's explicit command, never the model's (there is
        deliberately no delete tool).
        """
        result = self._forget_matches(text)
        doomed_keys = {f["key"] for f in result["profile"]}
        kept = [f for f in self.facts
                if f.get("key") not in doomed_keys]
        if result["profile"]:
            self.facts = kept
            try:
                with self._connect() as conn:
                    conn.executemany(
                        "DELETE FROM profile WHERE key = ?",
                        [(f["key"],) for f in result["profile"]])
                    conn.commit()
            except (sqlite3.Error, OSError):
                pass
            self.save()
        if result["episodes"]:
            try:
                with self._connect() as conn:
                    conn.executemany(
                        "DELETE FROM episodes WHERE id = ?",
                        [(e["id"],) for e in result["episodes"]])
                    conn.commit()
            except (sqlite3.Error, OSError):
                result["episodes"] = []
        return result
