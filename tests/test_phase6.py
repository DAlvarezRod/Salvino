"""Salvino Phase 6 tests — research, don't dead-end.

David's feedback, Nov 28, 2026, after running Salvino with Ollama
up for the first time:

1. The brain told him the date/time was showing on his glasses —
   not true: the glasses aren't built yet, this is a CLI prototype.
   The system prompt and persona must say so, and never claim a
   lens display, a camera, or that the user is seeing anything.
2. He will not add formulas one by one — Salvino must research the
   web for anything it doesn't know, and *think*, not dead-end on
   a missing database entry ("what is the formula of a triple
   integral" got "I don't know that formula yet" because the DB
   lacks it and Wikipedia missed that phrasing).

All tests use fakes (no live Ollama, no network): the hermetic
conftest stubs ``urllib.request.urlopen``, so web-search tests
inject their own fake urlopen returning canned DuckDuckGo HTML.
"""

import json
import urllib.error
from pathlib import Path

from agent import Agent
from brain import (
    ReasoningBrain,
    _dict_tools_to_executor,
    _executor_to_legacy_dict,
    build_system_prompt,
)
from camera import Camera
from llm import OllamaProvider
from persona import PERSONA_INTRO
from reasoning import IntentClassifier
from tools import AUTHORIZED_TOOLS, TOOL_SCHEMAS, validate_arguments
from web_search import _DDGParser, search_web

from test_phase5_v2 import ScriptedNativeLLM


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

class _FakeHTMLResponse:
    """A canned HTTP response body (HTML text, not JSON)."""

    def __init__(self, text):
        self._payload = text.encode("utf-8")

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeUrlopen:
    """Route requests by URL substring to canned bodies/errors.

    routes: list of (substring, body-or-exception). The first
    matching route wins; an unmatched URL raises URLError, so a
    test that searches the wrong endpoint fails loudly.
    """

    def __init__(self, routes):
        self.routes = list(routes)
        self.seen: list[str] = []

    def __call__(self, req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        self.seen.append(url)
        for needle, outcome in self.routes:
            if needle in url:
                if isinstance(outcome, Exception):
                    raise outcome
                return _FakeHTMLResponse(outcome)
        raise urllib.error.URLError("unexpected URL in test: " + url)


class WikiMiss:
    """A Wikipedia stand-in that finds nothing."""

    name = "wikipedia"

    def ask(self, question):
        return {"answer": "",
                "detail": f"No Wikipedia page found for '{question}'.",
                "source": "Wikipedia", "source_url": "", "sources": [],
                "provider": "wikipedia", "found": False, "error": ""}


class ResearchingNativeLLM:
    """A fake brain that researches when a tool fails.

    First call: get_formula. When the tool result says the
    formula was NOT found, it calls web_search instead of giving
    up. When the search results arrive, it answers from them and
    cites the source URL. That is the Phase 6 loop: miss ->
    research -> answer with a source.
    """

    name = "fake-native-llm"

    def __init__(self):
        self.calls = []

    def available(self):
        return True

    def chat_with_tools(self, messages, tools):
        self.calls.append(messages)
        last = messages[-1]
        if last.get("role") == "tool":
            data = json.loads(last["content"])
            if not data.get("found"):
                return {"found": True, "content": "",
                        "tool_calls": [{"name": "web_search",
                                        "arguments": {
                                            "query": "triple integral formula"}}],
                        "provider": "fake-native-llm", "error": ""}
            return {"found": True,
                    "content": ("The triple integral of f over a volume V "
                                "is ∭_V f(x,y,z) dV, computed as the "
                                "iterated integral ∫∫∫ f(x,y,z) dz dy dx. "
                                "Source: " + data.get("source_url", "")),
                    "tool_calls": [], "provider": "fake-native-llm",
                    "error": ""}
        return {"found": True, "content": "",
                "tool_calls": [{"name": "get_formula",
                                "arguments": {"topic": "triple integral"}}],
                "provider": "fake-native-llm", "error": ""}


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


# Canned DuckDuckGo HTML-endpoint page: one result behind the
# uddg redirect wrapper, one plain link — both with snippets.
_DDG_HTML_PAGE = """\
<html><body><div class="results">
<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fen.wikipedia.org%2Fwiki%2FTriple_integral&amp;rut=abc">Triple integral - Wikipedia</a>
<a class="result__snippet" href="https://en.wikipedia.org/wiki/Triple_integral">In mathematics, a triple integral is an integral over a three-dimensional region.</a>
<a rel="nofollow" class="result__a" href="https://mathworld.wolfram.com/TripleIntegral.html">Triple Integral -- from Wolfram MathWorld</a>
<a class="result__snippet" href="https://mathworld.wolfram.com/TripleIntegral.html">A triple integral is a generalization of a double integral.</a>
</div></body></html>"""

# Canned DuckDuckGo Lite page (different classes, same idea).
_DDG_LITE_PAGE = """\
<html><body><table>
<tr><td><a class="result-link" href="https://en.wikipedia.org/wiki/Triple_integral">Triple integral - Wikipedia</a></td></tr>
<tr><td class="result-snippet">In mathematics, a triple integral is an integral over a three-dimensional region.</td></tr>
</table></body></html>"""

_CHALLENGE_PAGE = """\
<html><body><h1>DuckDuckGo</h1>
<p>Unfortunately, bots use DuckDuckGo too.</p>
<p>Please complete the following challenge to confirm this search was made by a human.</p>
</body></html>"""

_EMPTY_PAGE = "<html><body><p>no results here</p></body></html>"

# The mathematically right answer, written by the test author
# (not by any model): volume integral + iterated form.
TRIPLE_INTEGRAL_ANSWER = (
    "The triple integral of f over a volume V is ∭_V f(x,y,z) dV, "
    "computed as the iterated integral ∫∫∫ f(x,y,z) dz dy dx.")


# ---------------------------------------------------------------------------
# 1. Honest embodiment
# ---------------------------------------------------------------------------

def test_system_prompt_is_honest_about_prototype():
    prompt = build_system_prompt()
    low = prompt.lower()
    assert "prototype" in low
    assert "do not exist yet" in low
    assert "would appear" in low
    assert "never claim you displayed something" in low
    assert "living in a pair of smart glasses" not in prompt
    assert "assistant living in a pair of smart glasses" not in prompt
    assert "on smart glasses" not in prompt


def test_system_prompt_tells_model_to_research_before_giving_up():
    prompt = build_system_prompt()
    assert "web_search" in prompt
    assert "RESEARCH, don't dead-end" in prompt
    assert "cite the source" in prompt.lower() \
        or "say where it came from" in prompt.lower()


def test_persona_intro_is_honest_about_prototype():
    assert "prototype" in PERSONA_INTRO.lower()
    assert "aren't built yet" in PERSONA_INTRO
    assert "on these glasses" not in PERSONA_INTRO
    assert "would appear there" in PERSONA_INTRO


def test_ask_with_reasoning_prompt_is_honest_about_prototype():
    # The ask path builds its own system prompt in llm.py — it
    # must not claim the glasses exist either.
    import inspect
    from llm import ask_with_reasoning
    source = inspect.getsource(ask_with_reasoning)
    assert "not built yet" in source
    assert "never claim anything" in source


# ---------------------------------------------------------------------------
# 2. web_search tool — parsing, failure, validation
# ---------------------------------------------------------------------------

def test_web_search_parses_duckduckgo_html():
    fake = FakeUrlopen([("duckduckgo.com", _DDG_HTML_PAGE)])
    result = search_web("triple integral formula", urlopen=fake)
    assert result["found"] is True
    assert len(result["results"]) == 2
    first, second = result["results"]
    # The uddg redirect wrapper is decoded to the real URL.
    assert first["url"] == "https://en.wikipedia.org/wiki/Triple_integral"
    assert "Triple integral" in first["title"]
    assert "three-dimensional region" in first["snippet"]
    assert second["url"] == "https://mathworld.wolfram.com/TripleIntegral.html"
    assert result["source_url"] == first["url"]
    assert first["url"] in result["detail"]
    assert result["kind"] == "web_search"


def test_web_search_parser_directly():
    parser = _DDGParser()
    parser.feed(_DDG_HTML_PAGE)
    assert len(parser.results) == 2
    assert parser.results[0]["url"] == \
        "https://en.wikipedia.org/wiki/Triple_integral"


def test_web_search_lite_fallback_when_html_endpoint_is_challenged():
    fake = FakeUrlopen([("html.duckduckgo.com", _CHALLENGE_PAGE),
                        ("lite.duckduckgo.com", _DDG_LITE_PAGE)])
    result = search_web("triple integral formula", urlopen=fake)
    assert result["found"] is True
    assert len(result["results"]) == 1
    assert result["results"][0]["url"] == \
        "https://en.wikipedia.org/wiki/Triple_integral"
    assert "three-dimensional region" in result["results"][0]["snippet"]
    # Both endpoints were tried: HTML first, Lite after the challenge.
    assert any("html.duckduckgo.com" in u for u in fake.seen)
    assert any("lite.duckduckgo.com" in u for u in fake.seen)


def test_web_search_no_results_is_honest():
    fake = FakeUrlopen([("duckduckgo.com", _EMPTY_PAGE)])
    result = search_web("zzzqqq not a real thing", urlopen=fake)
    assert result["found"] is False
    assert result["results"] == []
    assert "No web results" in result["detail"]
    # It tried both endpoints before admitting defeat.
    assert len(fake.seen) == 2


def test_web_search_network_failure_is_honest():
    fake = FakeUrlopen([("duckduckgo.com",
                         urllib.error.URLError("boom"))])
    result = search_web("triple integral formula", urlopen=fake)
    assert result["found"] is False
    assert result["results"] == []
    assert "unreachable" in result["detail"].lower()


def test_web_search_empty_query_is_honest():
    result = search_web("   ")
    assert result["found"] is False
    assert result["results"] == []


def test_web_search_tool_is_registered_and_validated():
    assert "web_search" in AUTHORIZED_TOOLS
    assert len(TOOL_SCHEMAS) == len(AUTHORIZED_TOOLS) == 10
    assert validate_arguments("web_search", {})[0] is False
    assert validate_arguments("web_search", {"query": ""})[0] is False
    assert validate_arguments(
        "web_search", {"query": "x", "max_results": 0})[0] is False
    assert validate_arguments(
        "web_search", {"query": "x", "max_results": 11})[0] is False
    assert validate_arguments(
        "web_search", {"query": "x", "max_results": "5"})[0] is False
    assert validate_arguments(
        "web_search", {"query": "x", "surprise": 1})[0] is False
    assert validate_arguments(
        "web_search", {"query": "x", "max_results": 3})[0] is True
    assert validate_arguments("web_search", {"query": "x"})[0] is True


def test_web_search_executor_rejects_unknown_tool():
    from tools import ToolExecutor
    executor = ToolExecutor(handlers={})
    result = executor.execute("web_search", {"query": "x"})
    # Authorized but unwired here — the agent wires the real
    # handler; an executor without one says so, never fakes it.
    assert result["found"] is False
    assert "no implementation" in result["detail"]


def test_web_search_in_legacy_tool_dicts(tmp_path):
    agent = _make_agent(tmp_path)
    executor = agent._brain_executor("test")
    legacy = _executor_to_legacy_dict(executor)
    assert "web_search" in legacy
    assert "search" in legacy  # legacy short alias
    back = _dict_tools_to_executor(agent._brain_tools("test"), False)
    assert "web_search" in back.handlers


# ---------------------------------------------------------------------------
# 3. The brain researches when a tool fails (mocked LLM, fake web)
# ---------------------------------------------------------------------------

def test_brain_researches_after_formula_miss(tmp_path):
    """End to end, the way David will use it: the model calls
    get_formula, it misses (triple integral is NOT in the DB),
    the model calls web_search, and the answer comes from the
    search results — with the source cited, never a dead-end."""
    fake = FakeUrlopen([("duckduckgo.com", _DDG_HTML_PAGE)])
    brain = ReasoningBrain(provider=ResearchingNativeLLM())
    agent = _make_agent(tmp_path, brain=brain, urlopen=fake)
    out, should_exit = agent.handle(
        "what is the formula of a triple integral?")
    assert should_exit is False
    assert "I don't know that formula yet" not in out
    assert "∭_V f(x,y,z) dV" in out
    assert "∫∫∫ f(x,y,z) dz dy dx" in out
    assert "en.wikipedia.org/wiki/Triple_integral" in out
    assert "Reasoned by fake-native-llm" in out
    # The search really ran: the fake saw a DuckDuckGo request.
    assert any("duckduckgo.com" in u for u in fake.seen)
    # Three model rounds: formula call, search call, compose.
    assert len(brain.provider.calls) == 3


# ---------------------------------------------------------------------------
# 4. No more dead-ends — the fall-through
# ---------------------------------------------------------------------------

def test_formula_miss_falls_through_to_brain(tmp_path):
    """Triple integral is NOT in the formula DB. With a brain
    configured, the formula pipeline hands the question to it
    instead of dead-ending — the brain answers from its own
    knowledge here (the scripted direct answer)."""
    script = {
        "what is the formula of triple integral?": {
            "content": TRIPLE_INTEGRAL_ANSWER, "tool_calls": []},
    }
    agent = _make_agent(tmp_path, brain=_native_brain(script))
    out, should_exit = agent._formula_pipeline("triple integral")
    assert should_exit is False
    assert "I don't know that formula yet" not in out
    assert "∭_V f(x,y,z) dV" in out
    assert "∫∫∫ f(x,y,z) dz dy dx" in out
    assert "Reasoned by fake-native-llm" in out


def test_formula_miss_without_llm_is_honest(tmp_path):
    """Same question, no brain configured: the dead-end is still
    honest — and it says what was searched."""
    agent = _make_agent(tmp_path)
    assert agent.brain.available() is False
    out, should_exit = agent._formula_pipeline("triple integral")
    assert should_exit is False
    assert "I don't know that formula yet" in out
    assert "formula database" in out
    assert "Wikipedia" in out


def test_ask_miss_falls_through_to_brain(tmp_path):
    """The `ask` command never tried the brain first — on a
    Wikipedia miss it now hands the question to the brain."""
    script = {
        "what is the formula of a triple integral?": {
            "content": TRIPLE_INTEGRAL_ANSWER, "tool_calls": []},
    }
    agent = _make_agent(tmp_path, brain=_native_brain(script),
                        llm_provider=WikiMiss())
    out, should_exit = agent.handle(
        "ask what is the formula of a triple integral?")
    assert should_exit is False
    assert "I don't know that yet" not in out
    assert "∭_V f(x,y,z) dV" in out
    assert "Reasoned by fake-native-llm" in out


def test_ask_miss_without_llm_is_honest(tmp_path):
    agent = _make_agent(tmp_path, llm_provider=WikiMiss())
    out, should_exit = agent.handle(
        "ask what is the formula of a triple integral?")
    assert should_exit is False
    assert "I don't know that yet" in out


def test_formula_miss_with_failing_brain_is_honest(tmp_path):
    """Brain configured but failing (Ollama down): the pipeline
    tried it, it failed, and the dead-end says the brain could
    not answer — not that none is configured."""
    from test_phase5_v2 import FailingNativeLLM
    agent = _make_agent(
        tmp_path, brain=ReasoningBrain(provider=FailingNativeLLM()))
    out, should_exit = agent._formula_pipeline("triple integral")
    assert should_exit is False
    assert "I don't know that formula yet" in out
    # The DETAIL is wrapped at 40 chars by the HUD renderer, so
    # match on whitespace-normalised text.
    flat = " ".join(out.split())
    assert "brain could not answer" in flat


# ---------------------------------------------------------------------------
# 5. The brain still never runs arbitrary tools
# ---------------------------------------------------------------------------

def test_web_search_results_are_text_never_a_tool_call(tmp_path):
    """A search result that looks like a tool call must never be
    executed: the brain composes from result text, and the text
    JSON recovery only accepts registered tools."""
    from brain import _parse_text_tool_call
    assert _parse_text_tool_call(
        '{"name": "web_search", "arguments": {"query": "x"}}') == {
            "name": "web_search", "arguments": {"query": "x"}}
    # But a result *pretending* to be a shell command is not a tool.
    assert _parse_text_tool_call(
        '{"name": "run_shell", "arguments": {"cmd": "rm -rf /"}}') is None
    assert _parse_text_tool_call(
        '{"name": "delete_memory", "arguments": {}}') is None
