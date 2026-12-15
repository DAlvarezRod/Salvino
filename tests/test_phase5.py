"""Salvino Phase 5 tests — LLM-first reasoning, classifier as fallback.

The pivot David asked for: "don't add each question alone, make it
think by itself. Like a human." So these tests do NOT add training
examples for the 8 failing inputs — they prove the LLM brain reasons
about them, with a MOCKED LLM (no live call, no key, no Ollama):

  "hola Slavino", "que dia es mañana?", "que funciones tienes?",
  "cual es la formula de velocidad?", "formula velocdad",
  "me siento triste", "formula of velocity", "velocity"

The mocked LLM returns a CALL line (the model deciding which tool
fits) or a direct reply; the brain executes the real tool and the
real second pass. That proves the *loop* — reason -> act -> compose
— not a memorised answer. The no-LLM tests then state honestly
which of the 8 the local fallback can and cannot do.
"""
import json
import shutil
import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import pytest

from agent import Agent
from brain import ReasoningBrain, build_system_prompt, parse_call
from camera import Camera
from language import (MONTHS_ES, WEEKDAYS_ES, date_shift,
                      format_relative_date, now_bogota)
from reasoning import IntentClassifier

INTENTS_FILE = Path(__file__).parent.parent / "data" / "intents.json"
PROJECT_ROOT = Path(__file__).parent.parent


class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _first_sentence(text: str) -> str:
    import re
    text = " ".join(text.split())
    m = re.search(r"\.\s", text)
    return text[: m.start() + 1] if m else text


class ScriptedLLM:
    """A fake LLM that 'reasons' by script.

    ``script`` maps the user's last message to the model's reply:
    a direct answer, or a ``CALL: <tool> <args>`` line. On the
    second pass (the message starts with "Short answer for the
    lens:") it composes from the tool result, starting from the
    short answer — the way a good model would.
    """

    name = "fake-llm"

    def __init__(self, script, second_pass=None):
        self.script = dict(script)
        self.second_pass = dict(second_pass or {})
        self.calls = []

    def available(self):
        return True

    def chat(self, messages):
        self.calls.append(messages)
        last_user = next((m["content"] for m in reversed(messages)
                          if m["role"] == "user"), "")
        if last_user.startswith("Short answer for the lens:"):
            short = last_user.split("Short answer for the lens: ",
                                    1)[1].split("\n")[0].strip()
            detail = last_user.split("Tool result (", 1)[1]
            detail = detail.split(": ", 1)[1].split("\n\n")[0]
            text = f"{short}. {detail}"
            return {"answer": _first_sentence(text), "detail": text,
                    "source": "fake-llm", "source_url": "", "sources": [],
                    "provider": "fake-llm", "found": True, "error": ""}
        text = self.script.get(last_user, "I don't know.")
        return {"answer": _first_sentence(text), "detail": text,
                "source": "fake-llm", "source_url": "", "sources": [],
                "provider": "fake-llm", "found": True, "error": ""}


class FailingLLM:
    name = "fake-llm"

    def available(self):
        return True

    def chat(self, messages):
        return {"answer": None, "detail": "LLM error: HTTP 429.",
                "source": "fake-llm", "source_url": "", "sources": [],
                "provider": "fake-llm", "found": False,
                "error": "HTTP 429"}


class SecondCallFailsLLM(ScriptedLLM):
    """First call works (a CALL), the compose call fails."""

    def chat(self, messages):
        last_user = next((m["content"] for m in reversed(messages)
                          if m["role"] == "user"), "")
        if last_user.startswith("Short answer for the lens:"):
            return {"answer": None, "detail": "LLM error: HTTP 500.",
                    "source": "fake-llm", "source_url": "", "sources": [],
                    "provider": "fake-llm", "found": False,
                    "error": "HTTP 500"}
        return super().chat(messages)


class DeadProvider:
    name = "none"

    def available(self):
        return False

    def chat(self, messages):
        raise AssertionError("dead provider must never be called")


class DeadBrain:
    def available(self):
        return False

    def reason(self, *args, **kwargs):
        raise AssertionError("dead brain must never reason")


class ExplodingClassifier:
    def classify(self, text):
        raise AssertionError(
            "classifier must not run when the LLM brain is available")


def make_classifier(tmp_path):
    copy = tmp_path / "intents.json"
    shutil.copy(INTENTS_FILE, copy)
    return IntentClassifier(intents_path=copy, use_sklearn=False)


def make_agent(tmp_path, brain=None, **kwargs):
    return Agent(camera=Camera(data_file=tmp_path / "captures.json"),
                 memory_path=tmp_path / "memory.json",
                 conversation_path=tmp_path / "conversation.json",
                 missed_path=tmp_path / "missed.json",
                 classifier=make_classifier(tmp_path),
                 brain=brain if brain is not None else DeadBrain(),
                 **kwargs)


def make_brain(script):
    return ReasoningBrain(provider=ScriptedLLM(script))


def make_tools(tmp_path, plain="test"):
    """Real brain tools, wired to a no-LLM agent."""
    agent = make_agent(tmp_path)
    return agent._brain_tools(plain)


# The mocked LLM's reasoning for David's 8 failing inputs. Note what
# this is NOT: no training examples, no phrase patterns. The model
# decides the tool from the meaning — including correcting the typo
# in "formula velocdad" and in the name "Slavino" by reasoning.
EIGHT_SCRIPT = {
    "hola Slavino": "Hola, David — ¿qué necesitas? Estoy aquí para ayudarte.",
    "que dia es mañana?": "CALL: date tomorrow",
    "que funciones tienes?": "CALL: capabilities",
    "cual es la formula de velocidad?": "CALL: formula velocity",
    "formula velocdad": "CALL: formula velocity",
    "me siento triste": "Lo siento mucho, David. Estoy aquí para escucharte. Cuéntame qué pasó, a tu ritmo.",
    "formula of velocity": "CALL: formula velocity",
    "velocity": "CALL: formula velocity",
}


def _tomorrow_es() -> str:
    now = now_bogota()
    target = now + timedelta(days=1)
    return format_relative_date(target, "es", 1)


def _yesterday_en() -> str:
    now = now_bogota()
    target = now + timedelta(days=-1)
    return format_relative_date(target, "en", -1)


# -- brain unit: parsing + system prompt --------------------------------------

def test_parse_call_extracts_tool_and_args():
    assert parse_call("CALL: formula velocity") == ("formula", "velocity")
    assert parse_call("call: date tomorrow") == ("date", "tomorrow")
    assert parse_call("CALL: capabilities") == ("capabilities", "")
    assert parse_call("Hello there.") is None
    assert parse_call("CALL:") is None
    assert parse_call("") is None


def test_system_prompt_has_today_tools_and_name_rule():
    prompt = build_system_prompt()
    now = now_bogota()
    assert str(now.year) in prompt
    # Phase 5 v2: native function calling — the prompt names the
    # tools (no more "CALL:" text protocol) and the memory rule.
    assert "date_shift" in prompt
    assert "get_datetime" in prompt
    assert "save_memory" in prompt
    assert "formula" in prompt and "wikipedia" in prompt
    assert "date" in prompt
    assert "Slavino" in prompt
    assert "misspell your name" in prompt
    assert "never invent" in prompt.lower()


def test_brain_unavailable_without_provider():
    brain = ReasoningBrain(provider=DeadProvider())
    assert brain.available() is False
    result = brain.reason("hello")
    assert result["found"] is False
    assert "No LLM configured" in result["detail"]


# -- brain unit: direct answers -------------------------------------------------

def test_brain_direct_answer_no_tool(tmp_path):
    brain = make_brain({"hola": "Hola, David — ¿qué necesitas?"})
    result = brain.reason("hola", tools={})
    assert result["found"] is True
    assert result["kind"] == "greeting"
    assert "Hola" in result["hud"]


def test_brain_direct_kind_empathy_for_spanish_feeling(tmp_path):
    brain = make_brain({
        "me siento triste": "Lo siento mucho. Estoy aquí."})
    result = brain.reason("me siento triste", tools={})
    assert result["found"] is True
    assert result["kind"] == "empathy"
    assert "Lo siento" in result["hud"]


def test_brain_direct_kind_greeting_with_name_typo(tmp_path):
    brain = make_brain({
        "hola Slavino": "Hola, David — ¿qué necesitas?"})
    result = brain.reason("hola Slavino", tools={})
    assert result["found"] is True
    assert result["kind"] == "greeting"


# -- brain unit: tool calls -------------------------------------------------------

def test_brain_call_formula_uses_real_db(tmp_path):
    brain = make_brain({"what is the formula for velocity":
                        "CALL: formula velocity"})
    result = brain.reason("what is the formula for velocity",
                          tools=make_tools(tmp_path))
    assert result["found"] is True
    assert result["kind"] == "formula"
    assert result["tool"] == "get_formula"
    assert "v = d / t" in result["detail"]
    assert "v = d / t" in result["hud"]


def test_brain_call_formula_spanish_topic_fuzzy_matches(tmp_path):
    tools = make_tools(tmp_path)
    entry = tools["formula"]("velocidad")
    assert entry["found"] is True
    assert entry["hud"] == "v = d / t"


def test_brain_call_date_tomorrow_computes_real_date(tmp_path):
    brain = make_brain({"que dia es mañana?": "CALL: date tomorrow"})
    result = brain.reason("que dia es mañana?",
                          tools=make_tools(tmp_path, "que dia es mañana?"))
    assert result["found"] is True
    assert result["kind"] == "date"
    assert _tomorrow_es() in result["detail"]
    assert _tomorrow_es() in result["hud"]


def test_brain_call_date_yesterday_computes_real_date(tmp_path):
    brain = make_brain({"what day was yesterday?":
                        "CALL: date yesterday"})
    result = brain.reason("what day was yesterday?",
                          tools=make_tools(tmp_path))
    assert result["found"] is True
    assert _yesterday_en() in result["detail"]


def test_brain_call_capabilities_lists_real_commands(tmp_path):
    brain = make_brain({"que funciones tienes?": "CALL: capabilities"})
    result = brain.reason("que funciones tienes?",
                          tools=make_tools(tmp_path,
                                           "que funciones tienes?"))
    assert result["found"] is True
    assert result["kind"] == "capabilities"
    assert "Traducir" in result["detail"]
    assert "Fórmulas" in result["detail"]


def test_brain_call_unknown_tool_is_honest_failure(tmp_path):
    brain = make_brain({"teleport me": "CALL: teleport now"})
    result = brain.reason("teleport me", tools=make_tools(tmp_path))
    assert result["found"] is False
    assert "teleport" in result["detail"]


def test_brain_llm_failure_is_honest_failure(tmp_path):
    brain = ReasoningBrain(provider=FailingLLM())
    result = brain.reason("hello", tools={})
    assert result["found"] is False
    assert "429" in result["detail"]


def test_brain_second_call_failure_returns_tool_result(tmp_path):
    brain = ReasoningBrain(provider=SecondCallFailsLLM(
        {"formula of velocity": "CALL: formula velocity"}))
    result = brain.reason("formula of velocity",
                          tools=make_tools(tmp_path))
    assert result["found"] is True
    assert result["kind"] == "formula"
    assert "v = d / t" in result["hud"]
    assert "Velocity" in result["detail"]


# -- Gemini provider (OpenAI-compatible endpoint, mocked) ------------------------

def test_gemini_provider_mocked_chat(monkeypatch):
    from llm import GeminiProvider
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test-key")
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    def fake(req, timeout=30):
        assert req.full_url == ("https://generativelanguage.googleapis.com"
                                "/v1beta/openai/chat/completions")
        assert req.headers["X-goog-api-key"] == "gemini-test-key"
        body = json.loads(req.data.decode("utf-8"))
        assert body["model"] == "gemini-3.5-flash-lite"  # Phase 7 daily tier
        return FakeResponse({"choices": [{"message": {
            "content": "Hola, David. ¿Qué necesitas?"}}]})

    provider = GeminiProvider(urlopen=fake)
    assert provider.available() is True
    result = provider.chat([{"role": "user", "content": "hola"}])
    assert result["found"] is True
    assert "Hola" in result["answer"]
    assert result["provider"] == "gemini"


def test_gemini_unavailable_without_key(monkeypatch):
    from llm import GeminiProvider
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert GeminiProvider().available() is False


def test_default_llm_provider_priority(monkeypatch):
    from llm import default_llm_provider
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    assert default_llm_provider() is None

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    assert default_llm_provider().name == "env-llm"

    monkeypatch.setenv("GEMINI_API_KEY", "gemini-test")
    assert default_llm_provider().name == "gemini"

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    assert default_llm_provider().name == "ollama"


# -- relative dates (structural fix, works with or without an LLM) ---------------

@pytest.mark.parametrize("text,shift", [
    ("que dia es mañana?", 1),
    ("que dia es manana?", 1),
    ("what day is tomorrow?", 1),
    ("que dia es ayer?", -1),
    ("what day was yesterday?", -1),
    ("que dia es pasado mañana?", 2),
    ("what day is the day after tomorrow?", 2),
    ("que dia es hoy?", 0),
    ("what day is today?", 0),
])
def test_date_shift(text, shift):
    assert date_shift(text) == shift


def test_date_shift_none_without_relative_word():
    assert date_shift("que hora es?") is None
    assert date_shift("what time is it?") is None


def test_format_relative_date_tomorrow_is_computed():
    now = now_bogota()
    target = now + timedelta(days=1)
    expected = (f"Mañana es {WEEKDAYS_ES[target.weekday()]} "
                f"{target.day} de {MONTHS_ES[target.month - 1]} "
                f"de {target.year}")
    assert format_relative_date(target, "es", 1) == expected


# -- Spanish sentiment (general lexicon, not per-phrase) -------------------------

def test_spanish_sentiment_negative():
    from empathy import compose_empathy, sentiment_score
    assert sentiment_score("me siento triste")["label"] == "negative"
    assert sentiment_score("no me siento bien")["label"] == "negative"
    assert sentiment_score("estoy fatal hoy")["label"] == "negative"
    assert sentiment_score("estoy feliz")["label"] == "positive"


def test_spanish_empathy_composed_in_spanish():
    from empathy import compose_empathy
    result = compose_empathy("me siento triste")
    assert result["hud"] == "Lo siento mucho. Estoy aquí."
    assert "Soy una IA" in result["detail"]
    assert "really" not in result["detail"]


def test_english_empathy_still_english():
    from empathy import compose_empathy
    result = compose_empathy("I'm feeling bad")
    assert "I'm here" in result["hud"]
    assert "I'm an AI" in result["detail"]


# -- agent end to end with the mocked LLM: all 8 inputs ---------------------------

@pytest.mark.parametrize("text,card,needle", [
    ("hola Slavino", "GREETING", "Hola"),
    ("que dia es mañana?", "DATE", None),  # needle computed below
    ("que funciones tienes?", "CAPABILITIES", "Traducir"),
    ("cual es la formula de velocidad?", "FORMULA", "v = d / t"),
    ("formula velocdad", "FORMULA", "v = d / t"),
    ("me siento triste", "EMPATHY", "Lo siento"),
    ("formula of velocity", "FORMULA", "v = d / t"),
    ("velocity", "FORMULA", "v = d / t"),
])
def test_davids_eight_inputs_with_mocked_llm(tmp_path, text, card, needle):
    agent = make_agent(tmp_path, brain=make_brain(EIGHT_SCRIPT))
    out, should_exit = agent.handle(text)
    assert should_exit is False, out
    assert card in out, out
    assert "HMM" not in out, out
    # Phase 7/8.1: date + formula inputs are deterministic-
    # routed, the rest are reasoned by the (fake) LLM.
    if text == "que dia es mañana?" or "formula" in text:
        assert "deterministic routing" in out, out
    else:
        assert "Reasoned by fake-llm" in out, out
    expected = _tomorrow_es() if text == "que dia es mañana?" else needle
    assert expected in out, out


def test_classifier_never_runs_when_llm_available(tmp_path):
    agent = Agent(camera=Camera(data_file=tmp_path / "captures.json"),
                  memory_path=tmp_path / "memory.json",
                  conversation_path=tmp_path / "conversation.json",
                  missed_path=tmp_path / "missed.json",
                  classifier=ExplodingClassifier(),
                  brain=make_brain(EIGHT_SCRIPT))
    out, should_exit = agent.handle("hola Slavino")
    assert should_exit is False
    assert "GREETING" in out


def test_explicit_commands_bypass_the_brain(tmp_path):
    brain = make_brain(EIGHT_SCRIPT)
    agent = make_agent(tmp_path, brain=brain)
    out, _ = agent.handle("photo")
    assert "PHOTO" in out
    assert brain.provider.calls == [], "photo must not call the LLM"


def test_brain_failure_falls_back_to_local_brain(tmp_path):
    agent = make_agent(tmp_path,
                       brain=ReasoningBrain(provider=FailingLLM()))
    out, should_exit = agent.handle("que dia es hoy?")
    assert should_exit is False
    assert "DATE" in out, out
    assert "Reasoned by" not in out


def test_exit_still_exact_only_with_llm(tmp_path):
    agent = make_agent(tmp_path, brain=make_brain(EIGHT_SCRIPT))
    out, should_exit = agent.handle("que dia es hoy?")
    assert should_exit is False
    out, should_exit = agent.handle("bye")
    assert should_exit is True
    assert "GOODBYE" in out


# -- agent end to end with NO LLM: honest fallback ---------------------------------

def test_no_llm_relative_date_still_works(tmp_path):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle("que dia es mañana?")
    assert should_exit is False
    assert "DATE" in out
    assert _tomorrow_es() in out


def test_no_llm_spanish_empathy_now_works(tmp_path):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle("me siento triste")
    assert should_exit is False
    assert "EMPATHY" in out
    assert "Lo siento" in out


@pytest.mark.parametrize("text", [
    "hola Slavino",
    "cual es la formula de velocidad?",
    "formula velocdad",
    "formula of velocity",
    "velocity",
    "que funciones tienes?",
])
def test_no_llm_honest_limits_ask_instead_of_guessing(tmp_path, text):
    """Without an LLM these need real reasoning, so the fallback
    must clarify or say it doesn't know — never exit, never fake."""
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle(text)
    assert should_exit is False, out
    assert "GOODBYE" not in out
    assert "HMM" in out or "I don't know" in out, out


# -- capabilities tool ------------------------------------------------------------

def test_capabilities_text_bilingual():
    from capabilities import capabilities_text
    en = capabilities_text("en")
    es = capabilities_text("es")
    assert "formula" in en["detail"].lower()
    assert "Fórmulas" in es["detail"]
    assert "Traducir" in es["detail"]
    assert en["kind"] == "capabilities" == es["kind"]


# -- setup script -------------------------------------------------------------------

# setup-llm.sh is the macOS/Linux script; on Windows the correct script
# is setup-llm.bat, and neither bash nor sh exists there. These two
# tests therefore skip cleanly on win32 (Windows-only test failures
# reported by David, Nov 16 2026: bash -n mangled the Windows path,
# returncode 127; sh raised FileNotFoundError [WinError 2]).
# They still run on Linux/macOS, where the shell exists.


@pytest.mark.skipif(sys.platform == "win32",
                    reason="setup-llm.sh is the Unix script; "
                           "Windows uses setup-llm.bat")
def test_setup_llm_sh_syntax_ok():
    result = subprocess.run(["bash", "-n",
                             str(PROJECT_ROOT / "setup-llm.sh")],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(sys.platform == "win32",
                    reason="setup-llm.sh is the Unix script; "
                           "Windows uses setup-llm.bat")
def test_setup_llm_sh_without_ollama_fails_gracefully(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)}
    result = subprocess.run(["sh", str(PROJECT_ROOT / "setup-llm.sh")],
                            capture_output=True, text=True, env=env)
    assert result.returncode == 1
    assert "ollama.com" in result.stdout


def test_setup_llm_bat_exists_and_covers_windows_setup():
    """Windows-appropriate coverage, content-only so it runs on every
    platform (never executes the .bat on Linux): setup-llm.bat must
    exist, be non-empty, pull the model, set OLLAMA_BASE_URL, and tell
    the user gracefully what to do when Ollama is missing."""
    bat = PROJECT_ROOT / "setup-llm.bat"
    assert bat.is_file(), "setup-llm.bat missing — it is the Windows setup"
    text = bat.read_text(encoding="utf-8", errors="replace")
    assert text.strip(), "setup-llm.bat is empty"
    assert "ollama pull llama3.2:3b" in text
    assert "OLLAMA_BASE_URL" in text
    assert "http://localhost:11434" in text
    assert "Ollama is not installed" in text
    assert "ollama.com" in text
    assert "GEMINI_API_KEY" in text
    assert "python agent.py" in text


def test_setup_llm_sh_content_covers_unix_setup():
    """Content twin of the .bat check: the Unix script must exist and
    carry the same essential setup (model pull, base URL, graceful
    missing-Ollama message). Runs everywhere; execution is covered by
    the two skipif-marked tests above on Unix."""
    sh = PROJECT_ROOT / "setup-llm.sh"
    assert sh.is_file(), "setup-llm.sh missing"
    text = sh.read_text(encoding="utf-8", errors="replace")
    assert text.strip(), "setup-llm.sh is empty"
    assert "ollama pull llama3.2:3b" in text
    assert "OLLAMA_BASE_URL" in text
    assert "ollama.com" in text
