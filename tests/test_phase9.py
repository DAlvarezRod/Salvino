"""Salvino Phase 9 tests — memory that compounds.

Hermetic: tmp SQLite stores, fake embedder, fake tiers. No
network, no keys (conftest clears env + blocks urlopen).

Locked in here:
- memory.json facts migrate into the SQLite profile on first
  run; the JSON file is kept as backup, never deleted.
- Episodes save/list/forget; forget previews before deleting.
- Recall ranks by embedding cosine when available, else by
  keyword/TF-IDF — and names the method either way.
- Privacy: hard/Nemotron payloads contain no profile/episode
  memory; recall questions route personal, never NVIDIA.
- The eval set is 55 with 5 seeded memory questions.
"""

import json
import sqlite3

from agent import Agent
from brain import ReasoningBrain
from evals.run_evals import load_questions, run_evals
from llm import GeminiEmbedder
from memory import PersonalMemory, extractive_summary
from routing import is_recall_question, route_question
from tools import ToolExecutor


class FakeEmbedder:
    """Deterministic bag-of-words embedder over a tiny vocab."""

    model = "fake-embed"

    VOCAB = ["bing", "search", "duckduckgo", "wikipedia",
             "gemini", "headers", "jazz", "music", "telescope",
             "roof", "calisthenics", "push"]

    def __init__(self, available=True):
        self._available = available

    def available(self):
        return self._available

    def embed(self, text):
        if not self._available:
            return None
        low = (text or "").lower()
        return [float(low.count(word)) for word in self.VOCAB]


class FakeTier:
    def __init__(self, name, reply="ok"):
        self.name = name
        self.reply = reply
        self.calls = []

    def available(self):
        return True

    def chat(self, messages):
        self.calls.append(messages)
        return {"found": True, "answer": self.reply,
                "detail": self.reply, "provider": self.name,
                "error": ""}

    def chat_with_tools(self, messages, tools):
        self.calls.append(messages)
        return {"found": True, "content": self.reply,
                "tool_calls": [], "provider": self.name,
                "error": ""}


def make_memory(tmp_path, embedder=None):
    return PersonalMemory(
        tmp_path / "memory.json",
        embedder=embedder if embedder is not None
        else FakeEmbedder(available=False))


# -- migration ----------------------------------------------------------------

def test_memory_json_migrates_to_sqlite_profile(tmp_path):
    (tmp_path / "memory.json").write_text(json.dumps({"facts": [
        {"key": "name", "value": "David",
         "text": "Your name is David."},
        {"key": "likes", "value": "jazz",
         "text": "remember that I like jazz"},
    ]}), encoding="utf-8")
    mem = make_memory(tmp_path)
    assert mem.get("likes") == "jazz"
    db = tmp_path / "salvino.db"
    assert db.exists()
    with sqlite3.connect(str(db)) as conn:
        rows = dict(conn.execute(
            "SELECT key, value FROM profile").fetchall())
        tables = {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
    assert rows == {"name": "David", "likes": "jazz"}
    assert {"profile", "episodes",
            "episode_embeddings"} <= tables
    # JSON backup kept, not deleted.
    assert (tmp_path / "memory.json").exists()
    # Second load reads the DB (authoritative), facts intact.
    mem2 = make_memory(tmp_path)
    assert mem2.get("likes") == "jazz"
    assert "jazz" in mem2.summary()


def test_seeds_when_no_json_and_remember_writes_profile(tmp_path):
    mem = make_memory(tmp_path)
    assert mem.get("name") == "David"
    mem.remember("remember that I like jazz")
    mem2 = make_memory(tmp_path)
    assert mem2.get("likes") == "jazz"


# -- episodes: save / list / forget --------------------------------------------

def test_episode_save_list_and_describe(tmp_path):
    mem = make_memory(tmp_path)
    ep = mem.add_episode(
        "Replaced DuckDuckGo with Bing for web search.",
        date="2026-12-15")
    assert ep["id"] and ep["date"] == "2026-12-15"
    recent = mem.episodes()
    assert recent[0]["summary"].startswith("Replaced DuckDuckGo")
    described = mem.describe()
    assert "Profile" in described
    assert "[2026-12-15]" in described
    assert "forget <text>" in described


def test_forget_preview_then_delete_episode_and_profile(tmp_path):
    mem = make_memory(tmp_path)
    mem.remember("remember that I like jazz")
    mem.add_episode("Purple telescope Zephyr-9 approved.",
                    date="2026-12-10")
    preview = mem.preview_forget("purple telescope")
    assert len(preview["episodes"]) == 1
    assert mem.episodes()  # preview deleted nothing
    deleted = mem.forget("purple telescope")
    assert len(deleted["episodes"]) == 1
    assert mem.episodes() == []
    assert mem.recall("purple telescope")["results"] == []
    deleted = mem.forget("jazz")
    assert [f["key"] for f in deleted["profile"]] == ["likes"]
    assert mem.get("likes") is None
    assert make_memory(tmp_path).get("likes") is None


def test_extractive_summary_is_deterministic():
    exchanges = [
        {"user": "what is the bitcoin price?",
         "assistant": "$44,700"},
        {"user": "que dia es mañana?", "assistant": "miércoles"},
        {"user": "what is the bitcoin price?",
         "assistant": "$44,700"},
    ]
    summary = extractive_summary(exchanges)
    assert "bitcoin price" in summary
    assert "que dia es mañana" in summary
    assert summary.count("bitcoin") == 1  # deduped
    assert extractive_summary([]) == ""


# -- recall ranking ---------------------------------------------------------------

def test_semantic_recall_ranks_by_cosine(tmp_path):
    mem = make_memory(tmp_path, embedder=FakeEmbedder())
    mem.add_episode("Bing replaced DuckDuckGo for web search.",
                    date="2026-12-15")
    mem.add_episode("Listened to jazz music all evening.",
                    date="2026-12-14")
    mem.add_episode("Fixed Gemini headers auth.",
                    date="2026-12-13")
    found = mem.recall("what did we decide about bing search?")
    assert found["method"] == "semantic"
    assert found["results"][0]["date"] == "2026-12-15"
    assert "Bing" in found["results"][0]["summary"]
    assert found["results"][0]["score"] > 0.25


def test_keyword_recall_fallback_names_method(tmp_path):
    mem = make_memory(tmp_path)  # embedder unavailable
    mem.add_episode("Bing replaced DuckDuckGo for web search "
                    "after bot-check failures.", date="2026-12-15")
    mem.add_episode("Calisthenics: push-ups 15/13/14.",
                    date="2026-12-14")
    found = mem.recall("web search provider decision")
    assert found["method"] == "keyword"
    assert "Bing" in found["results"][0]["summary"]
    context = mem.context_for("web search decision")
    assert "keyword recall" in context
    assert "[2026-12-15]" in context
    assert "Your name is David." in context  # profile rides along


def test_recall_no_match_is_honest_empty(tmp_path):
    mem = make_memory(tmp_path)
    mem.add_episode("Bing search decision.", date="2026-12-15")
    assert mem.recall("quantum chromodynamics lecture")[
        "results"] == []
    empty = make_memory(tmp_path / "sub")
    assert empty.recall("anything") == {
        "method": "none", "results": []}


# -- embedder transport -------------------------------------------------------------

def test_gemini_embedder_headers_and_parse(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.test-key")
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {"embedding": {"values": [0.1, 0.2, 0.3]}}
            ).encode()

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["headers"] = dict(req.header_items())
        seen["body"] = json.loads(req.data.decode())
        return Resp()

    emb = GeminiEmbedder(urlopen=fake_urlopen)
    assert emb.available() is True
    assert emb.model == "text-embedding-004"
    assert emb.embed("hola") == [0.1, 0.2, 0.3]
    assert seen["url"].endswith(
        "/models/text-embedding-004:embedContent")
    headers = {k.lower(): v for k, v in seen["headers"].items()}
    assert headers["x-goog-api-key"] == "AQ.test-key"
    assert headers["authorization"] == "Bearer " + "AQ.test-key"
    monkeypatch.setenv("GEMINI_EMBED_MODEL", "custom-embed")
    assert GeminiEmbedder().model == "custom-embed"


def test_gemini_embedder_unavailable_without_key():
    emb = GeminiEmbedder()
    assert emb.available() is False
    assert emb.embed("hola") is None


# -- routing + privacy ----------------------------------------------------------------

def test_recall_questions_route_personal():
    for text in ("what did we decide about web search?",
                 "remember when we fixed the headers?",
                 "¿qué decidimos sobre el buscador?",
                 "te acuerdas de lo de Bing?",
                 # recall beats current-facts words inside it
                 "what did we decide about the bitcoin price?"):
        assert is_recall_question(text), text
        assert route_question(text)["route"] == "personal", text
    assert route_question(
        "what is the current price of bitcoin?")["route"] == \
        "current"


def test_hard_payload_has_no_memory(tmp_path):
    mem = make_memory(tmp_path)
    mem.add_episode("Secret episode about the telescope roof.",
                    date="2026-12-15")
    context = mem.context_for("telescope")
    assert "telescope" in context  # context exists to leak
    nemotron = FakeTier("nemotron", reply="Proof: ...")
    gemini = FakeTier("gemini", reply="daily")
    brain = ReasoningBrain(providers={"gemini": gemini,
                                      "nemotron": nemotron})
    result = brain.reason(
        "prove that sqrt(2) is irrational",
        history=[{"role": "user", "content": "telescope roof"}],
        tools=ToolExecutor(handlers={}, language="en"),
        memory_facts=context)
    assert result["provider"] == "nemotron"
    blob = " ".join(m.get("content", "")
                    for m in nemotron.calls[0])
    assert "telescope" not in blob
    assert "Your name is David" not in blob
    assert gemini.calls == []


def test_personal_recall_never_reaches_nemotron(tmp_path):
    mem = make_memory(tmp_path)
    mem.add_episode("Bing replaced DuckDuckGo for search.",
                    date="2026-12-15")
    gemini = FakeTier("gemini", reply="We chose Bing.")
    nemotron = FakeTier("nemotron", reply="never asked")
    brain = ReasoningBrain(providers={"gemini": gemini,
                                      "nemotron": nemotron})
    result = brain.reason(
        "what did we decide about web search?",
        tools=ToolExecutor(handlers={}, language="en"),
        memory_facts=mem.context_for("web search"))
    assert result["route"] == "personal"
    assert result["provider"] == "gemini"
    assert nemotron.calls == []
    blob = " ".join(m.get("content", "") for m in gemini.calls[0])
    assert "Bing replaced DuckDuckGo" in blob


def test_current_compose_gets_no_memory(tmp_path):
    mem = make_memory(tmp_path)
    mem.add_episode("Secret telescope episode.",
                    date="2026-12-15")
    gemini = FakeTier("gemini", reply="BTC $44,700 (CoinDesk).")

    def _search(args):
        return {"found": True, "kind": "search",
                "hud": "BTC ~$44,700",
                "detail": "BTC $44,700 https://example.com",
                "source_url": "https://example.com"}

    brain = ReasoningBrain(providers={"gemini": gemini})
    brain.reason("what is the current price of bitcoin?",
                 tools=ToolExecutor(
                     handlers={"web_search": _search},
                     language="en"),
                 memory_facts=mem.context_for("telescope"))
    blob = " ".join(m.get("content", "") for m in gemini.calls[0])
    assert "telescope" not in blob
    assert "Your name is David" not in blob


# -- agent commands ---------------------------------------------------------------------

def make_agent(tmp_path, brain=None):
    return Agent(memory_path=tmp_path / "memory.json",
                 conversation_path=tmp_path / "conversation.json",
                 missed_path=tmp_path / "missed.json",
                 brain=brain if brain is not None
                 else ReasoningBrain(providers={}),
                 embedder=FakeEmbedder(available=False))


def test_memory_and_forget_commands(tmp_path):
    agent = make_agent(tmp_path)
    agent.memory.add_episode("Purple telescope Zephyr-9.",
                             date="2026-12-10")
    out, should_exit = agent.handle("memory")
    assert should_exit is False
    assert "Purple telescope" in out
    assert "Your name is David." in out
    out, _ = agent.handle("forget purple telescope")
    assert "forget confirm" in out
    assert agent.memory.episodes()  # not yet deleted
    out, _ = agent.handle("forget confirm")
    assert "Forgotten" in out
    assert "Purple telescope" in out  # listing of what matched
    assert agent.memory.episodes() == []
    out, _ = agent.handle("forget purple telescope")
    assert "Nothing matches" in out


def test_save_today_and_exit_save_episode(tmp_path):
    gemini = FakeTier(
        "gemini",
        reply="Discussed replacing DuckDuckGo with Bing.")
    brain = ReasoningBrain(providers={"gemini": gemini})
    agent = make_agent(tmp_path, brain=brain)
    out, _ = agent.handle("save today")
    assert "Nothing to save" in out
    agent._record_exchange("what did we decide about search?",
                           "Bing, after the bot check.")
    out, _ = agent.handle("save today")
    assert "Saved today's episode" in out
    assert "DuckDuckGo with Bing" in out  # daily-tier summary
    assert len(agent.memory.episodes()) == 1
    # Exit with new exchanges saves another; exit clean saves none.
    agent._record_exchange("tell me a joke", "A joke.")
    out, should_exit = agent.handle("salir")
    assert should_exit is True
    assert "Saved today's episode" in out
    assert len(agent.memory.episodes()) == 2
    agent2 = make_agent(tmp_path / "b")
    out, should_exit = agent2.handle("salir")
    assert should_exit is True
    assert "Saved" not in out


def test_exit_episode_extractive_without_tier(tmp_path):
    agent = make_agent(tmp_path)  # no providers at all
    agent._record_exchange("what is photosynthesis?",
                           "Plants convert light.")
    out, should_exit = agent.handle("exit")
    assert should_exit is True
    episodes = agent.memory.episodes()
    assert len(episodes) == 1
    assert "photosynthesis" in episodes[0]["summary"]


def test_recall_tool_via_executor(tmp_path):
    agent = make_agent(tmp_path)
    agent.memory.add_episode("Bing replaced DuckDuckGo.",
                             date="2026-12-15")
    executor = agent._brain_executor("what did we decide?")
    result = executor.execute(
        "recall_memory", {"query": "search provider bing"})
    assert result["found"] is True
    assert "Bing" in result["detail"]
    assert "keyword" in result["detail"]
    result = executor.execute(
        "recall_memory", {"query": "quantum lecture notes"})
    assert result["found"] is False
    assert "do not remember" in result["detail"]


# -- eval set ----------------------------------------------------------------------------

def test_eval_memory_questions_seeded():
    questions = load_questions()
    assert len(questions) == 55
    memory_qs = [q for q in questions
                 if q["category"] == "memory"]
    assert len(memory_qs) == 5
    for q in memory_qs:
        assert q["expected_route"] == "personal"
        assert q.get("setup"), q["id"]
        assert route_question(q["question"])["route"] == \
            "personal", q["id"]


def test_runner_applies_setup_hook():
    seeded = []

    def answer(text, history):
        return {"found": True, "route": "personal",
                "hud": "Bing", "detail": "We chose Bing.",
                "provider": "fake", "source_url": ""}

    answer.setup = lambda q: seeded.append(q["id"])
    questions = [q for q in load_questions()
                 if q["category"] == "memory"][:1]
    report = run_evals(questions, answer_fn=answer, delay=0)
    assert seeded == ["mem-01"]
    assert report["score"] == 1
