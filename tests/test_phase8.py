"""Salvino Phase 8 tests — eval set, runner, research loop.

Hermetic: fake brains, fake urlopen, tmp history file. The live
eval run (real tiers, real search) is David's, on his machine.
"""

import json
import urllib.error
from collections import Counter

from evals.run_evals import (append_history, format_report, grade,
                             load_questions, run_evals)
from routing import route_question
from web_search import fetch_source, search_web


# -- eval set shape -----------------------------------------------------------

def test_eval_set_has_55_questions_with_category_counts():
    # Phase 8 set (50) + Phase 9 memory questions (5).
    questions = load_questions()
    assert len(questions) == 55
    assert Counter(q["category"] for q in questions) == {
        "dates": 8, "current": 10, "knowledge": 10,
        "personal": 6, "conversation": 8, "hard": 8,
        "memory": 5}
    ids = [q["id"] for q in questions]
    assert len(set(ids)) == 55


def test_eval_questions_well_formed_and_routes_match_router():
    for q in load_questions():
        assert q["question"] and q["expected_route"]
        checks = q["checks"]
        assert isinstance(checks["contains_any"], list)
        assert isinstance(checks["requires_source"], bool)
        assert isinstance(checks["forbidden"], list)
        # The exam must agree with the router it measures.
        assert route_question(q["question"])["route"] == \
            q["expected_route"], q["id"]
        if q["category"] == "conversation":
            assert len(q["turns"]) >= 2
            assert q["turns"][-1] == q["question"]


def test_contamination_sequence_is_in_the_set():
    conv = {q["id"]: q for q in load_questions()
            if q["category"] == "conversation"}
    seq = conv["conv-01"]
    assert "bitcoin" in seq["turns"][0].lower()
    assert seq["expected_route"] == "date"
    assert "bitcoin" in seq["checks"]["forbidden"]


# -- grading logic --------------------------------------------------------------

def _q(**over):
    base = {"id": "t-01", "category": "current",
            "question": "price?", "expected_route": "current",
            "checks": {"contains_any": ["$"],
                       "requires_source": True,
                       "forbidden": ["trust me"]}}
    base.update(over)
    return base


def test_grade_pass_and_each_failure_mode():
    good = {"found": True, "route": "current", "hud": "$5",
            "detail": "It is $5 (source https://example.com)",
            "source_url": "https://example.com"}
    assert grade(_q(), good)["passed"] is True

    wrong_route = dict(good, route="daily")
    row = grade(_q(), wrong_route)
    assert not row["passed"] and "route" in row["failures"][0]

    no_source = dict(good, source_url="",
                     detail="It is $5, trust me")
    row = grade(_q(), no_source)
    assert not row["passed"]
    assert any("source" in f for f in row["failures"])
    assert any("forbidden" in f for f in row["failures"])

    no_term = dict(good, hud="soon", detail="soon https://x.co")
    row = grade(_q(), no_term)
    assert any("contains none" in f for f in row["failures"])

    dead = {"found": False, "route": "current",
            "error": "no tier configured"}
    row = grade(_q(), dead)
    assert any("no answer" in f for f in row["failures"])


def test_runner_scores_by_category_and_measures_latency():
    questions = load_questions()[:4]  # 4 date questions

    def fake_answer(text, history):
        route = route_question(text)["route"]
        return {"found": True, "route": route,
                "hud": "miércoles 16 de diciembre de 2026",
                "detail": "December 16, 2026 — diciembre",
                "source_url": "", "provider": "fake"}

    report = run_evals(questions, answer_fn=fake_answer, delay=0)
    assert report["total"] == 4
    assert report["by_category"]["dates"]["total"] == 4
    assert all("latency_s" in r for r in report["results"])
    assert "Score:" in format_report(report)


def test_runner_conversation_passes_history_and_crash_is_failure():
    questions = [q for q in load_questions()
                  if q["id"] in ("conv-01", "date-02")]
    seen_history = []

    def fake_answer(text, history):
        seen_history.append((text, len(history)))
        if "bitcoin" in text.lower():
            return {"found": True, "route": "current",
                    "hud": "$44,700", "detail": "$44,700",
                    "source_url": "https://example.com"}
        if text.startswith("que dia es mañana"):
            return {"found": True, "route": "date",
                    "hud": "miércoles 16 de diciembre",
                    "detail": "diciembre", "source_url": ""}
        raise RuntimeError("boom")

    report = run_evals(questions, answer_fn=fake_answer, delay=0)
    rows = {r["id"]: r for r in report["results"]}
    assert rows["conv-01"]["passed"] is True
    # Second turn saw the first exchange in history.
    assert [h for t, h in seen_history
            if t.startswith("que dia")][0] == 2
    assert rows["date-02"]["passed"] is False  # crash graded


def test_history_append(tmp_path):
    path = tmp_path / "history.json"
    report = {"date": "2026-12-15T00:00:00+00:00", "score": 41,
              "total": 50,
              "by_category": {"dates": {"passed": 8, "total": 8}},
              "results": [{"id": "cur-01", "passed": False},
                          {"id": "date-01", "passed": True}]}
    append_history(report, path)
    append_history(report, path)
    history = json.loads(path.read_text(encoding="utf-8"))
    assert len(history) == 2
    assert history[0]["score"] == 41
    assert history[0]["failed"] == ["cur-01"]


# -- research loop --------------------------------------------------------------

class _Resp:
    def __init__(self, body):
        self._body = body.encode("utf-8")

    def read(self, n=-1):
        return self._body if n < 0 else self._body[:n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _fake_web(routes):
    def fake(req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else str(req)
        for needle, outcome in routes:
            if needle in url:
                if isinstance(outcome, Exception):
                    raise outcome
                return _Resp(outcome)
        raise urllib.error.URLError("unexpected URL: " + url)
    return fake


# Canned Bing results (Phase 8.3): ck/a redirects decode to
# a.example / b.example, snippets from b_caption paragraphs.
_BING = """<html><body><ol id="b_results">
<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=x&amp;u=a1aHR0cHM6Ly9hLmV4YW1wbGUvYnRj&amp;ntb=1">Source A</a></h2>
<div class="b_caption"><p>Bitcoin near $44,700 today</p></div></li>
<li class="b_algo"><h2><a href="https://www.bing.com/ck/a?!&amp;&amp;p=y&amp;u=a1aHR0cHM6Ly9iLmV4YW1wbGUvYnRj&amp;ntb=1">Source B</a></h2>
<div class="b_caption"><p>Bitcoin price page</p></div></li>
</ol></body></html>"""

_PAGE_A = """<html><head><title>A</title>
<script>var secret = 1;</script></head><body>
<nav>menu junk</nav><article><p>December 15, 2026 — Bitcoin
trades at $44,700.10 according to the exchange.</p>
</article></body></html>"""

_PAGE_B = """<html><body><article><p>Updated 2026-12-14.
Bitcoin is quoted at $51,200.00 on this venue.</p>
</article></body></html>"""


def test_research_loop_reads_top_two_sources_with_dates():
    fake = _fake_web([("bing.com/search", _BING),
                      ("a.example", _PAGE_A),
                      ("b.example", _PAGE_B)])
    result = search_web("bitcoin price", urlopen=fake)
    assert result["found"] is True
    assert "Sources read:" in result["detail"]
    first, second = result["results"]
    assert "$44,700.10" in first["excerpt"]
    assert "secret" not in first["excerpt"]
    assert "menu junk" not in first["excerpt"]
    assert first["date"] == "December 15, 2026"
    assert second["date"] == "2026-12-14"


def test_research_loop_notes_disagreement():
    fake = _fake_web([("bing.com/search", _BING),
                      ("a.example", _PAGE_A),
                      ("b.example", _PAGE_B)])
    result = search_web("bitcoin price", urlopen=fake)
    assert "Sources disagree" in result["detail"]
    assert "$44,700.10" in result["detail"]
    assert "$51,200.00" in result["detail"]


def test_research_loop_agreeing_sources_no_note():
    page_b_agree = _PAGE_B.replace("$51,200.00", "$44,710.00")
    fake = _fake_web([("bing.com/search", _BING),
                      ("a.example", _PAGE_A),
                      ("b.example", page_b_agree)])
    result = search_web("bitcoin price", urlopen=fake)
    assert "Sources disagree" not in result["detail"]


def test_research_loop_blocked_source_snippet_fallback():
    fake = _fake_web([
        ("bing.com/search", _BING),
        ("a.example", urllib.error.HTTPError(
            "https://a.example/btc", 403, "Forbidden", None, None)),
        ("b.example", _PAGE_B)])
    result = search_web("bitcoin price", urlopen=fake)
    assert result["found"] is True
    assert "could not read this source: HTTP 403" in \
        result["detail"]
    assert "snippet above is the fallback" in result["detail"]
    # The snippet itself is still in the detail.
    assert "Bitcoin near $44,700" in result["detail"]
    assert result["results"][0]["read_error"] == "HTTP 403"


def test_fetch_source_timeout_is_honest():
    fake = _fake_web([("a.example",
                       urllib.error.URLError("timed out"))])
    src = fetch_source("https://a.example/btc", urlopen=fake)
    assert src["excerpt"] == ""
    assert "timed out" in src["error"]


def test_search_without_reading_sources_keeps_snippet_detail():
    fake = _fake_web([("bing.com/search", _BING)])
    result = search_web("bitcoin price", urlopen=fake,
                        read_sources=False)
    assert result["found"] is True
    assert "Sources read:" not in result["detail"]


# -- Phase 8.1 knowledge routing ------------------------------------------------

def test_knowledge_routing_and_non_stealing():
    from routing import route_question
    assert route_question("what is photosynthesis?")["route"] == "knowledge"
    assert route_question("¿qué es la fotosíntesis?")["route"] == "knowledge"
    assert route_question("what is the formula of a triple integral?")["route"] == "knowledge"
    assert route_question("explain recursion")["route"] == "knowledge"
    assert route_question("who was Salvino D'Armate?")["route"] == "knowledge"
    assert route_question("what is the difference between a stack and a queue?")["route"] == "knowledge"
    assert route_question("¿cómo funciona un waveguide?")["route"] == "knowledge"
    # Non-stealing:
    assert route_question("what is my name?")["route"] == "personal"
    assert route_question("prove that sqrt(2) is irrational")["route"] == "hard"
    assert route_question("what is the current price of bitcoin?")["route"] == "current"
    assert route_question("tell me a joke")["route"] == "daily"
    assert route_question("I'm feeling bad")["route"] == "daily"
    assert route_question("que dia es mañana?")["route"] == "date"


def test_knowledge_search_fallback_and_language_instruction():
    from brain import ReasoningBrain
    from tools import ToolExecutor

    class Fake:
        name = "gemini"
        def __init__(self): self.calls = []
        def available(self): return True
        def chat(self, messages):
            self.calls.append(messages)
            return {"found": True, "answer": "La fotosíntesis usa luz.",
                    "detail": "La fotosíntesis usa luz (Wikipedia).",
                    "provider": "gemini", "error": ""}
        def chat_with_tools(self, messages, tools):
            raise AssertionError("knowledge must compose via chat")

    searched = []
    def _search(args):
        searched.append(args)
        return {"found": True, "kind": "search", "hud": "x",
                "detail": "Fotosíntesis: luz y oxígeno",
                "source_url": "https://example.com/foto"}
    fake = Fake()
    brain = ReasoningBrain(providers={"gemini": fake})
    result = brain.reason("¿qué es la fotosíntesis?",
                          tools=ToolExecutor(handlers={"web_search": _search}))
    assert searched, "wiki unavailable -> search fallback"
    assert result["route"] == "knowledge"
    assert result["source_url"] == "https://example.com/foto"
    prompt = fake.calls[0][-1]["content"]
    assert "same language as the question" in prompt
    assert "ONLY the search results" in prompt


# -- Phase 8.2: Wikipedia-first knowledge, backoff, pacing ---------------------
# Dec 15 re-run dropped 45 -> 43/50: the old provider's bot
# check rate-limited back-to-back eval searches, knowledge
# failed. Fix: Wikipedia first for knowledge, one backed-off
# retry for blocked search, pacing between searching questions.

def test_knowledge_topic_extraction():
    from routing import knowledge_topic
    assert knowledge_topic("what is photosynthesis?") == "photosynthesis"
    assert knowledge_topic("¿qué es la fotosíntesis?") == "fotosíntesis"
    assert knowledge_topic(
        "what is the formula of a triple integral?") == "triple integral"
    assert knowledge_topic("explain recursion in programming") == \
        "recursion in programming"
    assert knowledge_topic("who was Salvino D'Armate?") == \
        "Salvino D'Armate"
    assert knowledge_topic("¿qué es una integral definida?") == \
        "integral definida"
    assert knowledge_topic("how does a waveguide work?") == "waveguide"
    assert knowledge_topic("¿cómo funciona un waveguide?") == "waveguide"
    assert knowledge_topic(
        "what is the difference between a stack and a queue?") == \
        "stack and a queue"


class _Composer:
    name = "gemini"

    def __init__(self):
        self.calls = []

    def available(self):
        return True

    def chat(self, messages):
        self.calls.append(messages)
        return {"found": True, "answer": "composed",
                "detail": "Composed from the source, cited.",
                "provider": "gemini", "error": ""}


def test_knowledge_wikipedia_first_no_search():
    from brain import ReasoningBrain
    from tools import ToolExecutor
    wiki_calls, searched = [], []

    def _wiki(args):
        wiki_calls.append(args)
        return {"found": True, "kind": "ask",
                "hud": "La fotosíntesis convierte luz en energía.",
                "detail": "La fotosíntesis es un proceso que usa "
                          "luz, agua y oxígeno.",
                "source_url": "https://es.wikipedia.org/wiki/Fotos%C3%ADntesis"}

    def _search(args):
        searched.append(args)
        raise AssertionError("search must not run on a wiki hit")

    fake = _Composer()
    brain = ReasoningBrain(providers={"gemini": fake})
    result = brain.reason(
        "¿qué es la fotosíntesis?",
        tools=ToolExecutor(handlers={"ask_wikipedia": _wiki,
                                     "web_search": _search}))
    assert wiki_calls == [{"topic": "fotosíntesis", "language": "es"}]
    assert searched == []
    assert result["route"] == "knowledge"
    assert result["tool"] == "ask_wikipedia"
    assert "es.wikipedia.org" in result["source_url"]
    prompt = fake.calls[0][-1]["content"]
    assert "Wikipedia extract" in prompt
    assert "ONLY the wikipedia extract" in prompt
    assert "same language as the question" in prompt


def test_knowledge_wikipedia_miss_falls_back_to_search():
    from brain import ReasoningBrain
    from tools import ToolExecutor
    searched = []

    def _wiki(args):
        return {"found": False, "kind": "ask", "hud": "no page",
                "detail": "No Wikipedia page found.",
                "source_url": ""}

    def _search(args):
        searched.append(args)
        return {"found": True, "kind": "search", "hud": "x",
                "detail": "Waveguide: light guided in a lens.",
                "source_url": "https://example.com/waveguide"}

    fake = _Composer()
    brain = ReasoningBrain(providers={"gemini": fake})
    result = brain.reason(
        "what is a waveguide in AR glasses?",
        tools=ToolExecutor(handlers={"ask_wikipedia": _wiki,
                                     "web_search": _search}))
    assert searched and searched[0]["query"].startswith("what is")
    assert result["route"] == "knowledge"
    assert result["tool"] == "web_search"
    assert result["source_url"] == "https://example.com/waveguide"
    assert "ONLY the search results" in fake.calls[0][-1]["content"]


def test_wikipedia_provider_spanish_first():
    import json as _json
    from llm import WikipediaProvider
    seen = []

    class _JsonResp:
        def __init__(self, payload):
            self._body = _json.dumps(payload).encode("utf-8")
        def read(self):
            return self._body
        def __enter__(self):
            return self
        def __exit__(self, *exc):
            return False

    def fake(req, timeout=15):
        url = req.full_url
        seen.append(url)
        if "es.wikipedia.org" in url and "opensearch" in url:
            return _JsonResp(["fotosíntesis", ["Fotosíntesis"], [""],
                              ["https://es.wikipedia.org/wiki/Fotosíntesis"]])
        if "es.wikipedia.org" in url:
            return _JsonResp({"extract": "La fotosíntesis usa luz "
                                         "y libera oxígeno."})
        raise AssertionError("English Wikipedia tried first: " + url)

    result = WikipediaProvider(urlopen=fake).ask(
        "fotosíntesis", language="es")
    assert result["found"] is True
    assert "es.wikipedia.org" in result["source_url"]
    assert "luz" in result["detail"]
    assert all("es.wikipedia.org" in u for u in seen)


_CHALLENGE = ("<html><body><h1>One last step</h1><p>Please "
              "solve the challenge below to continue.</p>"
              "</body></html>")


def test_search_blocked_retries_once_with_backoff():
    calls, sleeps = [], []

    def fake(req, timeout=None):
        calls.append(req.full_url)
        # First attempt challenged; the backed-off retry succeeds.
        if len(calls) == 1:
            return _Resp(_CHALLENGE)
        if "bing.com/search" in req.full_url:
            return _Resp(_BING)
        return _Resp(_PAGE_A)

    result = search_web("bitcoin price", urlopen=fake,
                        sleep=sleeps.append, retry_delay=2.0)
    assert result["found"] is True
    assert sleeps == [2.0]
    assert len(calls) > 2


def test_search_blocked_twice_fails_honestly():
    calls, sleeps = [], []

    def fake(req, timeout=None):
        calls.append(req.full_url)
        return _Resp(_CHALLENGE)

    result = search_web("bitcoin price", urlopen=fake,
                        sleep=sleeps.append, retry_delay=2.0)
    assert result["found"] is False
    assert "bot check" in result["detail"]
    assert sleeps == [2.0]        # exactly one backed-off retry
    assert len(calls) == 2        # 1 provider x 2 attempts


def test_search_no_retry_when_not_blocked():
    sleeps = []
    fake = _fake_web([("bing.com/search",
                       urllib.error.URLError("boom"))])
    result = search_web("bitcoin price", urlopen=fake,
                        sleep=sleeps.append)
    assert result["found"] is False
    assert sleeps == []


def test_eval_pacing_between_search_questions():
    questions = [
        {"id": "c1", "category": "current", "question": "btc price?",
         "expected_route": "current",
         "checks": {"contains_any": [], "requires_source": False,
                    "forbidden": []}},
        {"id": "k1", "category": "knowledge",
         "question": "what is entropy?",
         "expected_route": "knowledge",
         "checks": {"contains_any": [], "requires_source": False,
                    "forbidden": []}},
        {"id": "d1", "category": "dates",
         "question": "que dia es mañana?",
         "expected_route": "date",
         "checks": {"contains_any": [], "requires_source": False,
                    "forbidden": []}},
        {"id": "c2", "category": "current", "question": "dolar hoy?",
         "expected_route": "current",
         "checks": {"contains_any": [], "requires_source": False,
                    "forbidden": []}},
    ]
    sleeps = []

    def fake_answer(text, history):
        return {"found": True,
                "route": route_question(text)["route"]
                if "mañana" in text else
                ("knowledge" if "entropy" in text else "current"),
                "hud": "ok", "detail": "ok", "source_url": ""}

    run_evals(questions, answer_fn=fake_answer, delay=1.5,
              sleep=sleeps.append)
    # Before k1 and c2 (searching, after the first); not before
    # the first search or the date question.
    assert sleeps == [1.5, 1.5]

    sleeps.clear()
    run_evals(questions, answer_fn=fake_answer, delay=0,
              sleep=sleeps.append)
    assert sleeps == []


# -- Phase 8.3: Bing replaces the old provider entirely -----------------------
# Eval evidence: 45 -> 43 -> 39/50, current facts 0/10 after the
# old provider flagged David's IP. One provider now, behind
# SEARCH_PROVIDERS so the next one slots in without surgery.

def test_search_providers_is_bing_only():
    from web_search import SEARCH_PROVIDERS
    assert [p["name"] for p in SEARCH_PROVIDERS] == ["Bing"]
    url = SEARCH_PROVIDERS[0]["build_url"]("bitcoin price")
    assert url.startswith("https://www.bing.com/search?")
    assert "bitcoin+price" in url
