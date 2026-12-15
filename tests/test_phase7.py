"""Salvino Phase 7 tests — deterministic routing + tiered brain.

Dec 13, 2026 live validation findings these tests lock in:
1. "what is the current price of bitcoin?" — model had web_search
   and still answered from memory. Now: search forced first.
2. "que dia es mañana?" right after — answered about Bitcoin
   (context contamination). Now: date routing is deterministic,
   the model is never consulted for dates.
3. Personal questions must never reach NVIDIA (free tier logs
   inputs/outputs); hard questions go to Nemotron with ONLY the
   current message.
4. Quota/connection failure falls to the next tier WITH a note;
   an invalid key stops with an honest error, no silent downgrade.

All fakes, no network, no keys (hermetic conftest).
"""

from brain import ReasoningBrain
from llm import NvidiaProvider, classify_llm_error, tier_providers
from routing import route_question
from tools import ToolExecutor


class FakeTier:
    """A tier provider double recording every call."""

    def __init__(self, name, reply="ok", error=None):
        self.name = name
        self.reply = reply
        self.error = error
        self.calls = []

    def available(self):
        return True

    def chat(self, messages):
        self.calls.append(messages)
        if self.error:
            return {"found": False, "answer": None, "detail": "",
                    "provider": self.name, "error": self.error}
        return {"found": True, "answer": self.reply,
                "detail": self.reply, "provider": self.name,
                "error": ""}

    def chat_with_tools(self, messages, tools):
        self.calls.append(messages)
        if self.error:
            return {"found": False, "content": "", "tool_calls": [],
                    "provider": self.name, "error": self.error}
        return {"found": True, "content": self.reply,
                "tool_calls": [], "provider": self.name, "error": ""}


def _executor(search_result=None):
    def _search(args):
        if search_result is not None:
            return search_result
        return {"found": True, "kind": "search",
                "hud": "Bitcoin ~$97,000",
                "detail": "Bitcoin trades near $97,000 "
                          "(CoinDesk, https://example.com/btc)",
                "source_url": "https://example.com/btc"}
    return ToolExecutor(handlers={"web_search": _search},
                        language="en")


# -- routing table -----------------------------------------------------------

def test_route_table():
    assert route_question("que dia es mañana?")["route"] == "date"
    assert route_question("what day is it today?")["route"] == "date"
    assert route_question("¿qué fecha fue hace 32 años?")["route"] == "date"
    assert route_question("what date will it be in 80 days?")["route"] == "date"
    assert route_question(
        "what is the current price of bitcoin?")["route"] == "current"
    assert route_question("¿cuál es el precio del dólar hoy?")["route"] == "current"
    assert route_question("what is my name?")["route"] == "personal"
    assert route_question("prove that sqrt(2) is irrational")["route"] == "hard"
    assert route_question("tell me a joke")["route"] == "daily"


def test_date_shift_parsing():
    r = route_question("¿qué fecha fue hace 32 años?")
    assert r["args"] == {"unit": "years", "amount": -32, "language": "es"}
    r = route_question("what date will it be in 80 days?")
    assert r["args"]["amount"] == 80 and r["args"]["unit"] == "days"


# -- contamination fix ---------------------------------------------------------

def test_date_after_bitcoin_answers_the_date():
    gemini = FakeTier("gemini", reply="Bitcoin is $97,000 (CoinDesk).")
    brain = ReasoningBrain(providers={"gemini": gemini})
    history = [
        {"role": "user", "content": "what is the current price of bitcoin?"},
        {"role": "assistant", "content": "Bitcoin is $97,000."},
    ]
    result = brain.reason("que dia es mañana?", history=history,
                          tools=_executor(),
                          memory_facts="Your name is David.")
    assert result["found"] is True
    assert result["route"] == "date"
    assert result["provider"] == "deterministic"
    assert "bitcoin" not in result["detail"].lower()
    assert "Mañana es" in result["detail"]
    assert gemini.calls == []  # model never consulted


# -- current facts: search forced first ----------------------------------------

def test_bitcoin_searches_then_composes_with_source():
    gemini = FakeTier(
        "gemini",
        reply="Bitcoin is near $97,000 (CoinDesk, "
              "https://example.com/btc).")
    brain = ReasoningBrain(providers={"gemini": gemini})
    result = brain.reason("what is the current price of bitcoin?",
                          tools=_executor())
    assert result["found"] is True
    assert result["route"] == "current"
    assert result["tool"] == "web_search"
    assert "97,000" in result["detail"]
    assert result["source_url"] == "https://example.com/btc"
    # Search results ride in a user message (a synthetic tool
    # exchange is rejected by Gemini's endpoint, Dec 15 live).
    roles = [m["role"] for m in gemini.calls[0]]
    assert "tool" not in roles
    assert "97,000" in gemini.calls[0][-1]["content"]


def test_current_search_failure_is_honest_never_memory():
    gemini = FakeTier("gemini", reply="Bitcoin is $50,000, trust me.")
    brain = ReasoningBrain(providers={"gemini": gemini})
    failed = {"found": False, "kind": "search", "hud": "No results",
              "detail": "DuckDuckGo blocked the request.",
              "source_url": ""}
    result = brain.reason("what is the current price of bitcoin?",
                          tools=_executor(search_result=failed))
    assert result["found"] is True
    assert "will not guess from memory" in result["detail"]
    assert "50,000" not in result["detail"]
    assert gemini.calls == []  # never asked to answer from memory


# -- personal never to NVIDIA; hard only current message -----------------------

def test_personal_never_reaches_nemotron():
    gemini = FakeTier("gemini", reply="Your name is David.")
    nemotron = FakeTier("nemotron", reply="should never be asked")
    brain = ReasoningBrain(providers={"gemini": gemini,
                                      "nemotron": nemotron})
    result = brain.reason("what is my name?", tools=_executor(),
                          memory_facts="Your name is David.")
    assert result["provider"] == "gemini"
    assert nemotron.calls == []


def test_hard_goes_to_nemotron_with_current_message_only():
    gemini = FakeTier("gemini", reply="daily answer")
    nemotron = FakeTier("nemotron", reply="Proof: ...")
    brain = ReasoningBrain(providers={"gemini": gemini,
                                      "nemotron": nemotron})
    history = [{"role": "user", "content": "my secret project is X"},
               {"role": "assistant", "content": "noted"}]
    result = brain.reason("prove that sqrt(2) is irrational",
                          history=history, tools=_executor(),
                          memory_facts="Your name is David.")
    assert result["provider"] == "nemotron"
    assert result["route"] == "hard"
    sent = nemotron.calls[0]
    blob = " ".join(m.get("content", "") for m in sent)
    assert "secret project" not in blob      # no history
    assert "Your name is David" not in blob  # no memory facts
    assert gemini.calls == []


def test_daily_escalation_marker_reroutes_to_nemotron():
    gemini = FakeTier("gemini", reply="[ESCALATE] too hard for me")
    nemotron = FakeTier("nemotron", reply="Deep answer.")
    brain = ReasoningBrain(providers={"gemini": gemini,
                                      "nemotron": nemotron})
    result = brain.reason("help me think about quantum tunnelling",
                          tools=_executor())
    assert result["provider"] == "nemotron"
    assert result["escalated"] is True
    assert "Deep answer" in result["detail"]


# -- fallback policy -------------------------------------------------------------

def test_quota_falls_to_next_tier_with_note():
    gemini = FakeTier("gemini", error="HTTP 429")
    ollama = FakeTier("ollama", reply="Local answer.")
    brain = ReasoningBrain(providers={"gemini": gemini,
                                      "ollama": ollama})
    result = brain.reason("tell me a joke", tools=_executor())
    assert result["found"] is True
    assert result["provider"] == "ollama"
    assert result["fallback_from"] == ["gemini"]
    assert "gemini unavailable (HTTP 429)" in result["detail"]
    assert "answered by ollama" in result["detail"]


def test_connection_failure_falls_to_next_tier():
    gemini = FakeTier("gemini", error="connection reset")
    ollama = FakeTier("ollama", reply="Local answer.")
    brain = ReasoningBrain(providers={"gemini": gemini,
                                      "ollama": ollama})
    result = brain.reason("tell me a joke", tools=_executor())
    assert result["provider"] == "ollama"
    assert result["fallback_from"] == ["gemini"]


def test_invalid_key_stops_no_silent_downgrade():
    gemini = FakeTier("gemini", error="HTTP 401")
    ollama = FakeTier("ollama", reply="should not be used")
    brain = ReasoningBrain(providers={"gemini": gemini,
                                      "ollama": ollama})
    result = brain.reason("tell me a joke", tools=_executor())
    assert result["found"] is True
    assert result["kind"] == "error"
    assert "key rejected" in result["hud"]
    assert "did not silently fall back" in result["detail"]
    assert ollama.calls == []


def test_classify_llm_error():
    assert classify_llm_error("HTTP 401") == "auth"
    assert classify_llm_error("HTTP 403") == "auth"
    assert classify_llm_error("HTTP 400") == "auth"
    assert classify_llm_error("HTTP 429") == "quota"
    assert classify_llm_error("HTTP 503") == "connection"
    assert classify_llm_error("connection reset") == "connection"


# -- provider wiring -------------------------------------------------------------

def test_nvidia_provider_env(monkeypatch):
    monkeypatch.setenv("NVIDIA_API_KEY", "test-key")
    provider = NvidiaProvider()
    assert provider.available() is True
    assert provider.base_url == "https://integrate.api.nvidia.com/v1"
    assert "nemotron-3-ultra" in provider.model
    monkeypatch.setenv("NVIDIA_MODEL", "custom/model")
    assert NvidiaProvider().model == "custom/model"


def test_tier_providers_only_configured(monkeypatch):
    assert tier_providers() == {}
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("NVIDIA_API_KEY", "k")
    tiers = tier_providers()
    assert set(tiers) == {"gemini", "nemotron"}
    assert tiers["gemini"].model == "gemini-3.5-flash-lite"


def test_gemini_sends_x_goog_api_key_header(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.test-key")
    from llm import GeminiProvider
    h = GeminiProvider()._headers()
    assert h["x-goog-api-key"] == "AQ.test-key"
    assert h["Authorization"] == "Bearer AQ.test-key"
