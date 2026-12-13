"""Salvino Phase 3 tests — reasoning brain end to end.

No network in tests: Wikipedia / LLM / Ollama HTTP is mocked.
David's exact failing inputs:
  "I'm feeling bad", "I feel awful", "today was terrible",
  "I feel down", "everything sucks today", "I'm not doing great"
All of them must now get empathy, not Unknown.
"""
import json
import shutil
from pathlib import Path

import pytest

from agent import Agent
from camera import Camera
from reasoning import IntentClassifier

INTENTS_FILE = Path(__file__).parent.parent / "data" / "intents.json"


class WikiOK:
    """Fake provider that only knows photosynthesis."""
    name = "wikipedia"

    def ask(self, question, history=None):
        if "photosynthesis" in question.lower():
            return {"answer": "Photosynthesis is a system of biological processes.",
                    "detail": "Photosynthesis is a system of biological processes.",
                    "source": "Wikipedia — Photosynthesis",
                    "source_url": "https://en.wikipedia.org/wiki/Photosynthesis",
                    "sources": [{"title": "Photosynthesis",
                                 "url": "https://en.wikipedia.org/wiki/Photosynthesis"}],
                    "provider": "wikipedia", "found": True, "error": ""}
        return {"answer": None, "detail": f"No Wikipedia page found for '{question}'.",
                "source": "Wikipedia", "source_url": "", "sources": [],
                "provider": "wikipedia", "found": False, "error": ""}


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def make_classifier(tmp_path):
    copy = tmp_path / "intents.json"
    shutil.copy(INTENTS_FILE, copy)
    return IntentClassifier(intents_path=copy, use_sklearn=False)


def make_agent(tmp_path, **kwargs):
    return Agent(camera=Camera(data_file=tmp_path / "captures.json"),
                 memory_path=tmp_path / "memory.json",
                 conversation_path=tmp_path / "conversation.json",
                 missed_path=tmp_path / "missed.json",
                 classifier=make_classifier(tmp_path),
                 **kwargs)


# -- David's failing inputs, verbatim -----------------------------------------

@pytest.mark.parametrize("text", [
    "I'm feeling bad",
    "I feel awful",
    "today was terrible",
    "I feel down",
    "everything sucks today",
    "I'm not doing great",
])
def test_davids_failing_phrases_now_get_empathy(tmp_path, text):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle(text)
    assert should_exit is False
    assert "Unknown" not in out
    assert "EMPATHY" in out
    assert "Understood as empathy_distress" in out


def test_reasoning_trace_is_shown(tmp_path):
    agent = make_agent(tmp_path)
    out, _ = agent.handle("I'm feeling bad")
    assert "confidence" in out
    assert "Sentiment: negative" in out
    assert "bad" in out.lower()


def test_lonely_still_gets_loneliness_empathy(tmp_path):
    agent = make_agent(tmp_path)
    out, _ = agent.handle("I'm lonely")
    assert "EMPATHY" in out
    assert "not alone" in out.lower()


def test_tired_still_works_after_persona_rewrite(tmp_path):
    agent = make_agent(tmp_path)
    out, _ = agent.handle("I'm tired")
    assert "EMPATHY" in out
    assert "rest" in out.lower()


# -- Low confidence: clarify + log, never guess -------------------------------

def test_gibberish_asks_for_clarification_and_is_logged(tmp_path):
    agent = make_agent(tmp_path)
    out, _ = agent.handle("zxqv wobble fnord")
    assert "not sure" in out.lower()
    assert "Unknown command" not in out
    assert agent.missed.count() == 1
    assert agent.missed.recent(1)[0]["input"] == "zxqv wobble fnord"


def test_missed_command_shows_recent_misses(tmp_path):
    agent = make_agent(tmp_path)
    agent.handle("zxqv wobble fnord")
    out, _ = agent.handle("missed")
    assert "zxqv wobble fnord" in out
    assert "MISSED" in out


def test_missed_command_empty_is_fine(tmp_path):
    agent = make_agent(tmp_path)
    out, _ = agent.handle("missed")
    assert "No misses yet" in out


# -- Learn from misses: teach -------------------------------------------------

def test_teach_then_the_phrase_works(tmp_path):
    agent = make_agent(tmp_path)
    before, _ = agent.handle("I feel glum")
    assert "EMPATHY" not in before  # unseen word, low confidence
    out, _ = agent.handle("teach I feel glum -> empathy_distress")
    assert "Got it" in out or "Learned" in out
    after, _ = agent.handle("I feel glum")
    assert "EMPATHY" in after
    assert "Understood as empathy_distress" in after


def test_teach_bad_form_is_an_error_not_a_crash(tmp_path):
    agent = make_agent(tmp_path)
    out, _ = agent.handle("teach hello")
    assert "Use: teach" in out


def test_teach_unknown_intent_reports_known_intents(tmp_path):
    agent = make_agent(tmp_path)
    out, _ = agent.handle("teach hello -> not_an_intent")
    assert "Unknown intent" in out
    assert "empathy_distress" in out


# -- LLM brain: Ollama (free, local) + OpenAI key -----------------------------

def test_ollama_provider_mocked_chat(tmp_path, monkeypatch):
    from llm import OllamaProvider
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    def fake(req, timeout=120):
        return FakeResponse({"message": {
            "content": "Photosynthesis is how plants make food from light. "
                       "It uses sunlight and water."}})

    provider = OllamaProvider(urlopen=fake)
    assert provider.available() is True
    result = provider.ask("what is photosynthesis")
    assert result["found"] is True
    assert "Photosynthesis is how plants make food" in result["answer"]
    assert result["provider"] == "ollama"


def test_ollama_not_configured_is_unavailable(monkeypatch):
    from llm import OllamaProvider
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert OllamaProvider().available() is False


def test_env_llm_chat_mocked(monkeypatch):
    from llm import EnvLLMProvider
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)

    def fake(req, timeout=30):
        assert "Bearer sk-test-not-a-real-key" in req.headers["Authorization"]
        return FakeResponse({"choices": [{"message": {
            "content": "Photosynthesis is how plants make food. "
                       "It powers nearly all life on Earth."}}]})

    provider = EnvLLMProvider(urlopen=fake)
    assert provider.available() is True
    result = provider.chat([{"role": "user", "content": "what is photosynthesis"}])
    assert result["found"] is True
    assert "Photosynthesis" in result["answer"]


def test_ask_with_reasoning_uses_ollama_with_wikipedia_context(tmp_path, monkeypatch):
    from llm import ask_with_reasoning
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    seen_urls = []

    def fake(req, timeout=30):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        seen_urls.append(url)
        if "/api/chat" in url:
            return FakeResponse({"message": {
                "content": "Photosynthesis is how plants make food from light."}})
        if "opensearch" in url:
            return FakeResponse(["q", ["Photosynthesis"], [""],
                                 ["https://en.wikipedia.org/wiki/Photosynthesis"]])
        return FakeResponse({"extract": "Photosynthesis is a system of "
                                        "biological processes."})

    result = ask_with_reasoning("what is photosynthesis",
                                history=[{"role": "user", "content": "hi"}],
                                urlopen=fake)
    assert result["found"] is True
    assert "Photosynthesis is how plants make food" in result["answer"]
    assert result["provider"] == "ollama"
    assert result["sources"], "Wikipedia sources must ride along"
    assert any("/api/chat" in u for u in seen_urls)


def test_ask_with_reasoning_falls_back_to_wikipedia_without_llm(tmp_path, monkeypatch):
    from llm import ask_with_reasoning
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    def fake(req, timeout=15):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        if "opensearch" in url:
            return FakeResponse(["q", ["Photosynthesis"], [""],
                                 ["https://en.wikipedia.org/wiki/Photosynthesis"]])
        return FakeResponse({"extract": "Photosynthesis is a system of "
                                        "biological processes."})

    result = ask_with_reasoning("what is photosynthesis", urlopen=fake)
    assert result["found"] is True
    assert result["provider"] == "wikipedia"


# -- Conversation memory still works through the new pipeline ------------------

def test_conversation_memory_records_exchanges(tmp_path):
    agent = make_agent(tmp_path, llm_provider=WikiOK())
    agent.handle("ask what is photosynthesis")
    # Phase 5 v2: an exact duplicate of the previous exchange is
    # not recorded twice, so the second question differs.
    agent.handle("ask why is photosynthesis important")
    assert len(agent.conversation.exchanges) == 2
    assert agent.conversation.history()[0]["role"] == "user"


def test_classifier_routes_bare_question_with_trace(tmp_path):
    agent = make_agent(tmp_path, llm_provider=WikiOK())
    out, _ = agent.handle("what is photosynthesis")
    assert "Photosynthesis is a system" in out
    assert "Understood as ask_factual" in out
