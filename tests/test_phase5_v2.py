"""Salvino Phase 5 v2 tests — native Ollama function calling.

David's spec, implemented and proved here with MOCKED providers
(no live Ollama, no key, no network — nothing in this file calls
a real model):

* tools are declared as JSON Schemas and validated strictly
  before execution — unknown tools, wrong types, missing fields,
  out-of-range values, and extra arguments are all rejected;
* date arithmetic is computed (leap years, month ends, negative
  amounts), never guessed — the three questions David named
  ("¿Qué día es mañana?", "¿Qué fecha fue hace 32 años?",
  "¿Qué fecha será dentro de 80 días?") are answered from a
  fixed clock, so the expected answers are verified, not
  hardcoded into the code;
* the brain runs the native loop (system + history + memory ->
  tool_calls -> tool role message -> final answer) with a
  configurable iteration cap, timeouts, and honest failure;
* memory is only saved with explicit authorisation — an
  inferred fact is NOT stored;
* conversation history keeps the last 8 exchanges, drops older
  ones, and never records the same exchange twice.

The fixed clock is Monday 2026-11-16, 09:00 America/Bogota, so:
tomorrow is martes 17 de noviembre de 2026; 32 years ago is
miércoles 16 de noviembre de 1994; in 80 days is jueves 4 de
febrero de 2027 (verified with `date -d` during the build).
"""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

from agent import Agent, _explicit_memory_request
from brain import (
    ReasoningBrain,
    _parse_text_tool_call,
    build_system_prompt,
    max_tool_iterations,
)
from camera import Camera
from conversation import ConversationMemory
from language import now_bogota
from llm import (
    EnvLLMProvider,
    OllamaProvider,
    llm_timeout,
    parse_openai_tool_calls,
)
from reasoning import IntentClassifier
from tools import (
    AUTHORIZED_TOOLS,
    TOOL_SCHEMAS,
    ToolExecutor,
    add_months,
    add_years,
    shift_date,
    validate_arguments,
)

BOGOTA = ZoneInfo("America/Bogota")
FIXED_NOW = datetime(2026, 11, 16, 9, 0, tzinfo=BOGOTA)


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def read(self):
        return json.dumps(self._payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class ScriptedNativeLLM:
    """A fake LLM with native function calling.

    ``script`` maps the last user message to the model's reply:
    ``{"content": str, "tool_calls": [{"name", "arguments"}]}``.
    After a tool runs, the last message has role "tool" and the
    fake composes a final answer from the real tool result —
    the way a good model would. That proves the loop, not a
    memorised answer: the date in the reply comes from the tool.
    """

    name = "fake-native-llm"

    def __init__(self, script):
        self.script = dict(script)
        self.calls = []

    def available(self):
        return True

    def chat_with_tools(self, messages, tools):
        self.calls.append((messages, tools))
        last = messages[-1]
        if last.get("role") == "tool":
            data = json.loads(last["content"])
            hud = data.get("hud", "")
            text = f"{hud}. (Composed from the tool result.)"
            return {"found": True, "content": text, "tool_calls": [],
                    "provider": "fake-native-llm", "error": ""}
        user_text = last.get("content", "")
        reply = self.script.get(user_text)
        if reply is None:
            return {"found": True, "content": "I don't know.",
                    "tool_calls": [], "provider": "fake-native-llm",
                    "error": ""}
        return {"found": True,
                "content": reply.get("content", ""),
                "tool_calls": reply.get("tool_calls", []),
                "provider": "fake-native-llm", "error": ""}


class FailingNativeLLM:
    name = "fake-native-llm"

    def available(self):
        return True

    def chat_with_tools(self, messages, tools):
        return {"found": False, "content": "", "tool_calls": [],
                "provider": "fake-native-llm", "error": "Ollama down"}


class ExplodingNativeLLM(ScriptedNativeLLM):
    """Always calls a tool — the iteration cap must stop it."""

    def chat_with_tools(self, messages, tools):
        self.calls.append((messages, tools))
        return {"found": True, "content": "",
                "tool_calls": [{"name": "get_datetime",
                                "arguments": {"language": "en"}}],
                "provider": "fake-native-llm", "error": ""}


class RaisingNativeLLM:
    name = "fake-native-llm"

    def available(self):
        return True

    def chat_with_tools(self, messages, tools):
        raise ConnectionError("connection reset")


class ExplodingClassifier:
    def classify(self, text):
        raise AssertionError(
            "classifier must not run when the LLM brain is available")


def _executor(**kwargs):
    kwargs.setdefault("now", FIXED_NOW)
    return ToolExecutor(**kwargs)


def _native_brain(script):
    return ReasoningBrain(provider=ScriptedNativeLLM(script))


def _make_agent(tmp_path, brain=None, **kwargs):
    return Agent(camera=Camera(data_file=tmp_path / "captures.json"),
                 memory_path=tmp_path / "memory.json",
                 conversation_path=tmp_path / "conversation.json",
                 missed_path=tmp_path / "missed.json",
                 classifier=IntentClassifier(
                     intents_path=Path(__file__).parent.parent
                     / "data" / "intents.json", use_sklearn=False),
                 brain=brain,
                 **kwargs)


# ---------------------------------------------------------------------------
# Tool schemas + validation
# ---------------------------------------------------------------------------

def test_tool_schemas_are_well_formed():
    names = [s["function"]["name"] for s in TOOL_SCHEMAS]
    # 11 since Phase 9 added recall_memory (read-only).
    assert len(names) == len(set(names)) == 11
    assert set(names) == AUTHORIZED_TOOLS
    for schema in TOOL_SCHEMAS:
        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["name"] and fn["description"]
        params = fn["parameters"]
        assert params["type"] == "object"
        assert isinstance(params["properties"], dict)
        for req in params.get("required", []):
            assert req in params["properties"], fn["name"]
    # Critical operations are NOT tools — the model can never call them.
    for forbidden in ("exit", "take_photo", "record", "delete_memory",
                      "run_shell", "delete_fact", "shutdown"):
        assert forbidden not in AUTHORIZED_TOOLS


@pytest.mark.parametrize("tool,args", [
    ("date_shift", {"unit": "days", "amount": 1}),
    ("date_shift", {"unit": "years", "amount": -32}),
    ("date_shift", {"unit": "months", "amount": 3,
                    "base_date": "2026-01-31", "language": "es"}),
    ("get_datetime", {}),
    ("get_datetime", {"language": "es"}),
    ("calculate_math", {"expression": "x^2 - 4 = 0"}),
    ("ask_wikipedia", {"topic": "photosynthesis"}),
    ("get_formula", {"topic": "velocity"}),
    ("translate", {"text": "hola", "target_language": "English"}),
    ("get_capabilities", {}),
    ("get_memory", {}),
    ("get_memory", {"key": "name"}),
    ("save_memory", {"fact": "I like jazz"}),
])
def test_validate_arguments_accepts_good_calls(tool, args):
    ok, cleaned, error = validate_arguments(tool, args)
    assert ok, error
    assert cleaned == args


@pytest.mark.parametrize("tool,args,needle", [
    ("teleport", {}, "Unknown tool"),
    ("date_shift", {"unit": "days"}, "Missing required"),
    ("date_shift", {"unit": "fortnights", "amount": 1}, "must be one of"),
    ("date_shift", {"unit": "days", "amount": "tomorrow"}, "must be integer"),
    ("date_shift", {"unit": "days", "amount": True}, "must be integer"),
    ("date_shift", {"unit": "days", "amount": 100001}, "above the maximum"),
    ("date_shift", {"unit": "days", "amount": -100001}, "below the minimum"),
    ("date_shift", {"unit": "days", "amount": 1, "base_date": "16/11/2026"},
     "required format"),
    ("date_shift", {"unit": "days", "amount": 1, "evil": "rm -rf /"},
     "Unknown argument"),
    ("calculate_math", {"expression": ""}, "must not be empty"),
    ("calculate_math", {}, "Missing required"),
    ("get_datetime", {"language": "fr"}, "must be one of"),
    ("ask_wikipedia", {"topic": 42}, "must be string"),
    ("save_memory", "remember jazz", "must be a JSON object"),
])
def test_validate_arguments_rejects_bad_calls(tool, args, needle):
    ok, cleaned, error = validate_arguments(tool, args)
    assert not ok
    assert cleaned is None
    assert needle in error


def test_executor_rejects_unknown_tool_without_running_anything():
    ex = _executor()
    result = ex.execute("teleport", {"where": "Mars"})
    assert result["found"] is False
    assert "Unknown tool" in result["detail"]


def test_executor_rejects_invalid_args_without_running():
    called = []
    ex = _executor(handlers={"calculate_math":
                             lambda a: called.append(a) or {"found": True}})
    result = ex.execute("calculate_math", {"expression": 42})
    assert result["found"] is False
    assert called == []


# ---------------------------------------------------------------------------
# Date arithmetic — computed, never guessed
# ---------------------------------------------------------------------------

def test_add_years_leap_day_clamps_to_feb_28():
    leap = datetime(2024, 2, 29, 9, 0, tzinfo=BOGOTA)
    assert add_years(leap, 1) == datetime(2025, 2, 28, 9, 0, tzinfo=BOGOTA)
    assert add_years(leap, -1) == datetime(2023, 2, 28, 9, 0, tzinfo=BOGOTA)
    # Leap to leap keeps the day.
    assert add_years(leap, 4) == datetime(2028, 2, 29, 9, 0, tzinfo=BOGOTA)


def test_add_months_clamps_to_month_end():
    jan31 = datetime(2026, 1, 31, 9, 0, tzinfo=BOGOTA)
    assert add_months(jan31, 1) == datetime(2026, 2, 28, 9, 0, tzinfo=BOGOTA)
    # 2028 is a leap year: Jan 31 + 1 month is Feb 29.
    assert add_months(datetime(2028, 1, 31, 9, 0, tzinfo=BOGOTA), 1) \
        == datetime(2028, 2, 29, 9, 0, tzinfo=BOGOTA)
    assert add_months(jan31, -1) == datetime(2025, 12, 31, 9, 0, tzinfo=BOGOTA)
    assert add_months(datetime(2026, 12, 31, 9, 0, tzinfo=BOGOTA), 1) \
        == datetime(2027, 1, 31, 9, 0, tzinfo=BOGOTA)
    assert add_months(datetime(2026, 3, 31, 9, 0, tzinfo=BOGOTA), -1) \
        == datetime(2026, 2, 28, 9, 0, tzinfo=BOGOTA)


@pytest.mark.parametrize("unit,amount,expected", [
    ("days", 1, datetime(2026, 11, 17, 9, 0, tzinfo=BOGOTA)),
    ("days", -1, datetime(2026, 11, 15, 9, 0, tzinfo=BOGOTA)),
    ("days", 80, datetime(2027, 2, 4, 9, 0, tzinfo=BOGOTA)),
    ("weeks", 2, datetime(2026, 11, 30, 9, 0, tzinfo=BOGOTA)),
    ("weeks", -1, datetime(2026, 11, 9, 9, 0, tzinfo=BOGOTA)),
    ("months", 1, datetime(2026, 12, 16, 9, 0, tzinfo=BOGOTA)),
    ("months", -3, datetime(2026, 8, 16, 9, 0, tzinfo=BOGOTA)),
    ("years", -32, datetime(1994, 11, 16, 9, 0, tzinfo=BOGOTA)),
    ("years", 1, datetime(2027, 11, 16, 9, 0, tzinfo=BOGOTA)),
])
def test_shift_date_all_units(unit, amount, expected):
    assert shift_date(FIXED_NOW, unit, amount) == expected


def test_executor_date_shift_tomorrow_is_tuesday_17th():
    ex = _executor(language="es")
    result = ex.execute("date_shift", {"unit": "days", "amount": 1})
    assert result["found"] is True
    assert "martes 17 de noviembre de 2026" in result["hud"]


def test_executor_date_shift_32_years_ago_is_wednesday_1994():
    ex = _executor(language="es")
    result = ex.execute("date_shift", {"unit": "years", "amount": -32})
    assert result["found"] is True
    assert "miércoles 16 de noviembre de 1994" in result["hud"]


def test_executor_date_shift_80_days_is_february_2027():
    ex = _executor(language="es")
    result = ex.execute("date_shift", {"unit": "days", "amount": 80})
    assert result["found"] is True
    assert "jueves 4 de febrero de 2027" in result["hud"]


def test_executor_date_shift_english_labels():
    ex = _executor(language="en")
    result = ex.execute("date_shift", {"unit": "days", "amount": 1})
    assert "Tuesday, November 17, 2026" in result["hud"]
    result = ex.execute("date_shift", {"unit": "years", "amount": -32})
    assert "Wednesday, November 16, 1994" in result["hud"]


def test_executor_date_shift_with_base_date():
    ex = _executor(language="en")
    result = ex.execute("date_shift", {
        "unit": "years", "amount": 1, "base_date": "2024-02-29"})
    assert result["found"] is True
    assert "February 28, 2025" in result["hud"]


def test_executor_date_shift_invalid_base_date_is_honest_error():
    ex = _executor()
    result = ex.execute("date_shift", {
        "unit": "days", "amount": 1, "base_date": "2026-02-30"})
    assert result["found"] is False
    assert "not a real date" in result["detail"]


def test_executor_get_datetime_uses_bogota_clock():
    ex = _executor(language="es")
    result = ex.execute("get_datetime", {})
    assert result["found"] is True
    assert "lunes 16 de noviembre de 2026" in result["hud"]
    assert "09:00" in result["hud"]


# ---------------------------------------------------------------------------
# Native brain loop
# ---------------------------------------------------------------------------

def test_native_brain_calls_date_tool_and_composes():
    brain = _native_brain({
        "¿Qué día es mañana?": {
            "content": "",
            "tool_calls": [{"name": "date_shift",
                            "arguments": {"unit": "days", "amount": 1}}]},
    })
    result = brain.reason("¿Qué día es mañana?",
                          tools=_executor(language="es"))
    assert result["found"] is True
    assert "martes 17 de noviembre de 2026" in result["detail"]
    # Phase 7: date routing is deterministic — the model is
    # never consulted, so it can never contaminate the answer.
    assert result["provider"] == "deterministic"
    assert result["tool"] == "date_shift"  # the native tool name
    assert brain.provider.calls == []


def test_native_brain_answers_32_years_ago():
    brain = _native_brain({
        "¿Qué fecha fue hace 32 años?": {
            "content": "",
            "tool_calls": [{"name": "date_shift",
                            "arguments": {"unit": "years",
                                          "amount": -32}}]},
    })
    result = brain.reason("¿Qué fecha fue hace 32 años?",
                          tools=_executor(language="es"))
    assert result["found"] is True
    assert "miércoles 16 de noviembre de 1994" in result["detail"]


def test_native_brain_answers_in_80_days():
    brain = _native_brain({
        "¿Qué fecha será dentro de 80 días?": {
            "content": "",
            "tool_calls": [{"name": "date_shift",
                            "arguments": {"unit": "days",
                                          "amount": 80}}]},
    })
    result = brain.reason("¿Qué fecha será dentro de 80 días?",
                          tools=_executor(language="es"))
    assert result["found"] is True
    assert "jueves 4 de febrero de 2027" in result["detail"]


def test_native_brain_direct_answer_without_tool():
    brain = _native_brain({
        "hola Salvino": {"content": "Hola, David — ¿qué necesitas?",
                         "tool_calls": []},
    })
    result = brain.reason("hola Salvino", tools=_executor())
    assert result["found"] is True
    assert "Hola, David" in result["hud"]
    assert result["kind"] == "greeting"


def test_parse_text_tool_call_shapes():
    """Plain-text JSON tool calls are recognised in every shape a
    small model emits them; anything else is not a call."""
    assert _parse_text_tool_call(
        '{"name": "get_wikipedia", "parameters": '
        '{"topic": "photosynthesis"}}') == {
            "name": "ask_wikipedia",
            "arguments": {"topic": "photosynthesis"}}
    assert _parse_text_tool_call(
        '{"name": "wikipedia", "arguments": '
        '{"topic": "photosynthesis"}}') == {
            "name": "ask_wikipedia",
            "arguments": {"topic": "photosynthesis"}}
    assert _parse_text_tool_call(
        '{"name": "get_formula", "arguments": {"topic": "velocity"}}') == {
            "name": "get_formula", "arguments": {"topic": "velocity"}}
    assert _parse_text_tool_call(
        '{"function": {"name": "date_shift", "arguments": '
        '{"unit": "days", "amount": 1}}}') == {
            "name": "date_shift",
            "arguments": {"unit": "days", "amount": 1}}
    assert _parse_text_tool_call(
        '{"name": "get_wikipedia", "arguments": '
        '"{\\"topic\\": \\"photosynthesis\\"}"}') == {
            "name": "ask_wikipedia",
            "arguments": {"topic": "photosynthesis"}}
    assert _parse_text_tool_call("Photosynthesis is a system.") is None
    assert _parse_text_tool_call('{"answer": 42}') is None
    assert _parse_text_tool_call('{"name": "delete_memory", '
                                 '"arguments": {}}') is None
    assert _parse_text_tool_call("not json at all") is None
    assert _parse_text_tool_call("") is None


def test_native_brain_recovers_tool_call_emitted_as_text_json():
    """Regression (David's Windows run, Nov 16, 2026): the real
    llama3.2:3b answered a bare 'what is photosynthesis' with the
    tool call as plain-text JSON — no structured tool_calls — and
    Salvino showed the raw JSON as the DETAIL instead of running
    the tool. The brain must recover the call and execute it."""
    calls = []

    def _wiki(args):
        calls.append(args)
        return {"found": True, "kind": "ask",
                "hud": "Photosynthesis is a system.",
                "detail": "Photosynthesis is a system of biological "
                          "processes.",
                "source_url": "https://en.wikipedia.org/wiki/Photosynthesis"}

    brain = _native_brain({
        "tell me about photosynthesis": {
            "content": '{"name": "get_wikipedia", "parameters": '
                       '{"topic": "photosynthesis"}}',
            "tool_calls": []},
    })
    executor = ToolExecutor(handlers={"ask_wikipedia": _wiki},
                            now=FIXED_NOW)
    result = brain.reason("tell me about photosynthesis", tools=executor)
    assert calls == [{"topic": "photosynthesis"}]
    assert result["found"] is True
    assert result["tool"] == "ask_wikipedia"
    assert "Photosynthesis is a system" in result["detail"]
    assert '{"name"' not in result["detail"]
    assert '{"name"' not in result["hud"]


def test_text_tool_call_json_for_unknown_tool_is_not_executed():
    """A JSON blob naming a tool outside the authorised registry
    is NOT a call — it is answered as text, and nothing runs."""
    calls = []

    def _wiki(args):
        calls.append(args)
        return {"found": True, "kind": "ask", "hud": "x",
                "detail": "x", "source_url": ""}

    brain = _native_brain({
        "do something": {
            "content": '{"name": "delete_memory", "arguments": {}}',
            "tool_calls": []},
    })
    result = brain.reason(
        "do something",
        tools=ToolExecutor(handlers={"ask_wikipedia": _wiki},
                           now=FIXED_NOW))
    assert calls == []
    assert result["found"] is True
    assert result["tool"] == ""


def test_native_brain_unknown_tool_is_reported_and_recovers():
    # First round: hallucinated tool. Second round: direct answer.
    class RecoveringLLM(ScriptedNativeLLM):
        def chat_with_tools(self, messages, tools):
            self.calls.append((messages, tools))
            if len(self.calls) == 1:
                return {"found": True, "content": "",
                        "tool_calls": [{"name": "teleport",
                                        "arguments": {}}],
                        "provider": "fake-native-llm", "error": ""}
            return {"found": True,
                    "content": "I can't teleport — but I can help otherwise.",
                    "tool_calls": [], "provider": "fake-native-llm",
                    "error": ""}

    brain = ReasoningBrain(provider=RecoveringLLM({}))
    result = brain.reason("teleport me", tools=_executor())
    assert result["found"] is True
    assert "teleport" in result["detail"].lower()


def test_native_brain_invalid_args_are_fed_back_and_corrected():
    class CorrectingLLM(ScriptedNativeLLM):
        def chat_with_tools(self, messages, tools):
            self.calls.append((messages, tools))
            if len(self.calls) == 1:
                return {"found": True, "content": "",
                        "tool_calls": [{"name": "date_shift",
                                        "arguments": {"unit": "days",
                                                      "amount": "one"}}],
                        "provider": "fake-native-llm", "error": ""}
            if len(self.calls) == 2:
                # The tool message told it the argument was wrong.
                last_tool = messages[-1]
                assert last_tool["role"] == "tool"
                assert "must be integer" in last_tool["content"]
                return {"found": True, "content": "",
                        "tool_calls": [{"name": "date_shift",
                                        "arguments": {"unit": "days",
                                                      "amount": 1}}],
                        "provider": "fake-native-llm", "error": ""}
            return super().chat_with_tools(messages, tools)

    brain = ReasoningBrain(provider=CorrectingLLM({}))
    result = brain.reason("¿Qué día es mañana?",
                          tools=_executor(language="es"))
    assert result["found"] is True
    assert "martes 17 de noviembre de 2026" in result["detail"]


def test_native_brain_max_iterations_stops_a_looping_model(monkeypatch):
    monkeypatch.setenv("SALVINO_MAX_TOOL_ITERATIONS", "3")
    brain = ReasoningBrain(provider=ExplodingNativeLLM({}))
    result = brain.reason("tell me something", tools=_executor())
    assert result["found"] is True
    # It stopped after 3 tool rounds and answered with the last
    # real tool result instead of looping forever.
    assert len(brain.provider.calls) == 3
    assert "09:00" in result["hud"]


def test_native_brain_max_iterations_env_default_is_five(monkeypatch):
    monkeypatch.delenv("SALVINO_MAX_TOOL_ITERATIONS", raising=False)
    assert max_tool_iterations() == 5
    monkeypatch.setenv("SALVINO_MAX_TOOL_ITERATIONS", "2")
    assert max_tool_iterations() == 2


def test_native_brain_provider_failure_is_honest_failure():
    brain = ReasoningBrain(provider=FailingNativeLLM())
    result = brain.reason("hello", tools=_executor())
    assert result["found"] is False
    assert "Ollama down" in result["error"]


def test_native_brain_provider_exception_never_crashes():
    brain = ReasoningBrain(provider=RaisingNativeLLM())
    result = brain.reason("hello", tools=_executor())
    assert result["found"] is False


def test_native_brain_sends_history_and_memory_to_the_model():
    brain = _native_brain({
        "cuentame algo": {"content": "Claro.", "tool_calls": []},
    })
    history = [{"role": "user", "content": "¿Qué día es hoy?"},
               {"role": "assistant",
                "content": "Hoy es lunes 16 de noviembre de 2026"}]
    result = brain.reason("cuentame algo", history=history,
                          tools=_executor(language="es"),
                          memory_facts="Your name is David.")
    assert result["found"] is True
    messages, _tools = brain.provider.calls[0]
    assert messages[0]["role"] == "system"
    assert "David" in messages[0]["content"]  # memory, separate block
    # Today's real date, computed dynamically — the year in the
    # prompt is whatever year it actually is (a hardcoded "2026"
    # here rotted on Jan 1, 2027, the same way the hardcoded
    # weekday in test_contextual_date_chain rotted).
    assert str(now_bogota().year) in messages[0]["content"]
    roles = [m["role"] for m in messages]
    assert roles.count("user") == 2  # history user + new user
    assert _tools == TOOL_SCHEMAS  # the full native tool list is sent


def test_native_brain_history_is_capped_at_16_messages():
    brain = _native_brain({"hello": {"content": "Hi.", "tool_calls": []}})
    history = [{"role": "user", "content": f"q{i}"} for i in range(30)]
    brain.reason("hello", history=history, tools=_executor())
    messages, _ = brain.provider.calls[0]
    # system + 16 history + 1 user = 18 messages max.
    assert len(messages) == 18


def test_system_prompt_includes_memory_and_today(monkeypatch):
    prompt = build_system_prompt(
        now=FIXED_NOW, memory_facts="Your name is David.")
    assert "2026" in prompt
    assert "lunes 16 de noviembre de 2026" in prompt
    assert "David" in prompt
    assert "save_memory" in prompt
    assert "EXPLICITLY" in prompt


# ---------------------------------------------------------------------------
# Memory authorisation gate
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("recuerda que me gusta el jazz", True),
    ("remember that I like jazz", True),
    ("remember this: my dog is Max", True),
    ("recuerda esto, mi perro es Max", True),
    ("I like jazz", False),
    ("me gusta el jazz", False),
    ("my favourite colour is blue", False),
    ("naci en 2007", False),
])
def test_explicit_memory_request_detection(text, expected):
    assert _explicit_memory_request(text) is expected


def test_save_memory_rejected_without_authorisation():
    ex = _executor(memory_save_authorized=False)
    result = ex.execute("save_memory", {"fact": "I like jazz"})
    assert result["found"] is False
    assert "Not authorized" in result["detail"]


def test_save_memory_runs_with_authorisation(tmp_path):
    from memory import PersonalMemory
    mem = PersonalMemory(tmp_path / "memory.json")
    ex = ToolExecutor(
        handlers={"save_memory": lambda a: {
            "found": True, "kind": "memory",
            "hud": "Noted.", "detail": mem.remember(a["fact"])["text"],
            "source_url": ""}},
        memory_save_authorized=True)
    result = ex.execute("save_memory", {"fact": "I like jazz"})
    assert result["found"] is True
    assert mem.get("likes") == "jazz"


def test_inferred_fact_is_not_saved_by_the_brain(tmp_path):
    """The model inferred 'likes jazz' from chat, but the user
    never asked to remember it — the gate must refuse, and the
    brain must not store it. This is the test David's spec asks
    for: authorisation is program-enforced, not prompt-based."""
    agent = _make_agent(
        tmp_path,
        brain=_native_brain({
            "I like jazz": {
                "content": "",
                "tool_calls": [{"name": "save_memory",
                                "arguments": {"fact": "I like jazz"}}]},
        }))
    out, _ = agent.handle("I like jazz")
    assert agent.memory.get("likes") is None
    # The model was told the save was refused, so it asks instead.
    assert "remember" in out.lower() or "Not authorized" in out


def test_explicit_recuerda_saves_through_the_brain(tmp_path):
    agent = _make_agent(
        tmp_path,
        brain=_native_brain({
            "recuerda que me gusta el jazz": {
                "content": "",
                "tool_calls": [{"name": "save_memory",
                                "arguments": {"fact": "me gusta el jazz"}}]},
        }))
    out, _ = agent.handle("recuerda que me gusta el jazz")
    assert agent.memory.get("likes") == "el jazz" or any(
        "jazz" in f.get("text", "") for f in agent.memory.facts)


def test_get_memory_tool_reads_facts(tmp_path):
    agent = _make_agent(tmp_path)
    ex = agent._brain_executor("who am I?")
    result = ex.execute("get_memory", {"key": "name"})
    assert result["found"] is True
    assert "David" in result["hud"]
    result = ex.execute("get_memory", {})
    assert "Systems Engineering" in result["detail"]


# ---------------------------------------------------------------------------
# Contextual follow-ups, end to end (agent + native brain)
# ---------------------------------------------------------------------------

def test_contextual_date_chain(tmp_path):
    """¿Qué día es mañana? -> ¿y dentro de 80 días? -> ¿y hace
    32 años? Each follow-up is resolved from the conversation:
    the model sees the previous exchanges and calls the right
    shift. No per-question condition anywhere — the tool
    computes every answer."""
    script = {
        "¿Qué día es mañana?": {
            "content": "",
            "tool_calls": [{"name": "date_shift",
                            "arguments": {"unit": "days", "amount": 1}}]},
        "¿y dentro de 80 días?": {
            "content": "",
            "tool_calls": [{"name": "date_shift",
                            "arguments": {"unit": "days", "amount": 80}}]},
        "¿y hace 32 años?": {
            "content": "",
            "tool_calls": [{"name": "date_shift",
                            "arguments": {"unit": "years",
                                          "amount": -32}}]},
    }
    agent = _make_agent(tmp_path, brain=_native_brain(script))
    # Expected dates are computed from the real clock (like the
    # old Phase 5 tests), so this test stays true any day it runs.
    from datetime import timedelta
    from tools import format_shifted_date
    now = now_bogota()
    tomorrow = format_shifted_date(now + timedelta(days=1), "es", "days", 1)
    in_80 = format_shifted_date(now + timedelta(days=80), "es", "days", 80)
    # -32 years computed the same way the tool computes it (with
    # leap-year clamping), so this stays true any day it runs —
    # on Nov 16, 2026 that was "miércoles 16 de noviembre de
    # 1994"; on Nov 28, 2026 it is "lunes 28 de noviembre de
    # 1994". Hardcoding the weekday here rotted on Nov 17.
    from tools import shift_date
    thirty_two_years_ago = format_shifted_date(
        shift_date(now, "years", -32), "es", "years", -32)
    out1, _ = agent.handle("¿Qué día es mañana?")
    assert tomorrow in out1
    assert "deterministic routing" in out1  # Phase 7
    out2, _ = agent.handle("¿y dentro de 80 días?")
    assert in_80 in out2
    out3, _ = agent.handle("¿y hace 32 años?")
    # The tool computes -32 years with leap-year clamping; assert
    # the full weekday-bearing Spanish date it produced — year,
    # weekday, and language all in one dynamic expectation.
    assert thirty_two_years_ago in out3
    # Phase 7: the whole chain is deterministic — the model was
    # never consulted, so history cannot contaminate a date.
    assert agent.brain.provider.calls == []


def test_classifier_never_runs_with_native_llm(tmp_path):
    agent = _make_agent(
        tmp_path,
        brain=_native_brain({
            "hola": {"content": "Hola, David.", "tool_calls": []},
        }))
    agent.classifier = ExplodingClassifier()
    out, _ = agent.handle("hola")
    assert "Hola" in out


def test_native_brain_failure_falls_back_to_local_brain(tmp_path):
    agent = _make_agent(
        tmp_path, brain=ReasoningBrain(provider=FailingNativeLLM()))
    out, should_exit = agent.handle("que dia es hoy?")
    assert should_exit is False
    assert "DATE" in out  # the deterministic fallback answered


def test_agent_executor_formula_and_math_tools(tmp_path):
    agent = _make_agent(tmp_path)
    ex = agent._brain_executor("velocity")
    result = ex.execute("get_formula", {"topic": "velocity"})
    assert result["found"] is True
    assert "v = d / t" in result["hud"]
    result = ex.execute("calculate_math",
                        {"expression": "solve x^2 - 4 = 0"})
    assert result["found"] is True
    assert "2" in result["hud"]


def test_agent_executor_translate_tool(tmp_path):
    agent = _make_agent(tmp_path)
    ex = agent._brain_executor("translate hello")
    result = ex.execute("translate", {"text": "hello",
                                      "target_language": "Spanish"})
    assert result["found"] is True
    assert "hola" in result["hud"].lower()


def test_agent_executor_capabilities_tool(tmp_path):
    agent = _make_agent(tmp_path)
    ex = agent._brain_executor("que funciones tienes?")
    result = ex.execute("get_capabilities", {"language": "es"})
    assert result["found"] is True
    assert result["detail"]


# ---------------------------------------------------------------------------
# Conversation memory: cap 8 + no duplicates
# ---------------------------------------------------------------------------

def test_conversation_keeps_last_eight_and_drops_older(tmp_path):
    mem = ConversationMemory(tmp_path / "conversation.json")
    for i in range(10):
        mem.record(f"question {i}", f"answer {i}")
    assert len(mem.exchanges) == 8
    assert mem.exchanges[0]["user"] == "question 2"
    assert mem.exchanges[-1]["user"] == "question 9"


def test_conversation_does_not_record_duplicates(tmp_path):
    mem = ConversationMemory(tmp_path / "conversation.json")
    mem.record("same question", "same answer")
    mem.record("same question", "same answer")
    assert len(mem.exchanges) == 1
    mem.record("same question", "different answer")
    assert len(mem.exchanges) == 2


# ---------------------------------------------------------------------------
# Provider transport: native function calling over HTTP (mocked)
# ---------------------------------------------------------------------------

def test_parse_openai_tool_calls_string_arguments():
    message = {"tool_calls": [{
        "function": {"name": "date_shift",
                     "arguments": '{"unit": "days", "amount": 1}'}}]}
    calls, error = parse_openai_tool_calls(message)
    assert error == ""
    assert calls == [{"name": "date_shift",
                      "arguments": {"unit": "days", "amount": 1}}]


def test_parse_openai_tool_calls_malformed_arguments_is_error():
    message = {"tool_calls": [{
        "function": {"name": "date_shift",
                     "arguments": "{not json"}}]}
    calls, error = parse_openai_tool_calls(message)
    assert calls == []
    assert "Malformed" in error


def test_ollama_chat_with_tools_parses_tool_calls(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    payload = {"message": {"role": "assistant", "content": "",
                           "tool_calls": [{"function": {
                               "name": "date_shift",
                               "arguments": {"unit": "days",
                                             "amount": 1}}}]},
               "model": "llama3.2:3b", "done": True}
    provider = OllamaProvider(
        urlopen=lambda req, timeout=None: FakeResponse(payload))
    result = provider.chat_with_tools(
        [{"role": "user", "content": "mañana?"}], TOOL_SCHEMAS)
    assert result["found"] is True
    assert result["tool_calls"] == [
        {"name": "date_shift", "arguments": {"unit": "days", "amount": 1}}]


def test_ollama_chat_with_tools_unreachable_is_honest_failure(monkeypatch):
    import urllib.error
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")

    def _boom(req, timeout=None):
        raise urllib.error.URLError("Connection refused")

    provider = OllamaProvider(urlopen=_boom)
    result = provider.chat_with_tools(
        [{"role": "user", "content": "hi"}], TOOL_SCHEMAS)
    assert result["found"] is False
    assert "11434" in result["error"] or "refused" in result["error"]


def test_env_chat_with_tools_parses_openai_shape(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    payload = {"choices": [{"message": {
        "role": "assistant", "content": "",
        "tool_calls": [{"id": "call_1", "type": "function",
                        "function": {
                            "name": "get_formula",
                            "arguments": '{"topic": "velocity"}'}}]}}]}
    provider = EnvLLMProvider(
        urlopen=lambda req, timeout=None: FakeResponse(payload))
    result = provider.chat_with_tools(
        [{"role": "user", "content": "velocity"}], TOOL_SCHEMAS)
    assert result["found"] is True
    assert result["tool_calls"] == [
        {"name": "get_formula", "arguments": {"topic": "velocity"}}]


def test_llm_timeout_env(monkeypatch):
    monkeypatch.setenv("SALVINO_LLM_TIMEOUT", "12")
    assert llm_timeout() == 12.0
    monkeypatch.delenv("SALVINO_LLM_TIMEOUT", raising=False)
    assert llm_timeout() == 60.0
    monkeypatch.setenv("SALVINO_LLM_TIMEOUT", "not-a-number")
    assert llm_timeout() == 60.0


def test_brain_system_prompt_never_mentions_call_protocol():
    prompt = build_system_prompt()
    assert "CALL:" not in prompt
