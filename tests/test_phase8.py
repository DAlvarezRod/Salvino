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

def test_eval_set_has_50_questions_with_category_counts():
    questions = load_questions()
    assert len(questions) == 50
    assert Counter(q["category"] for q in questions) == {
        "dates": 8, "current": 10, "knowledge": 10,
        "personal": 6, "conversation": 8, "hard": 8}
    ids = [q["id"] for q in questions]
    assert len(set(ids)) == 50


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

    report = run_evals(questions, answer_fn=fake_answer)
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

    report = run_evals(questions, answer_fn=fake_answer)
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


_DDG = """<html><body>
<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fa.example%2Fbtc">Source A</a>
<a class="result__snippet">Bitcoin near $44,700 today</a>
<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fb.example%2Fbtc">Source B</a>
<a class="result__snippet">Bitcoin price page</a>
</body></html>"""

_PAGE_A = """<html><head><title>A</title>
<script>var secret = 1;</script></head><body>
<nav>menu junk</nav><article><p>December 15, 2026 — Bitcoin
trades at $44,700.10 according to the exchange.</p>
</article></body></html>"""

_PAGE_B = """<html><body><article><p>Updated 2026-12-14.
Bitcoin is quoted at $51,200.00 on this venue.</p>
</article></body></html>"""


def test_research_loop_reads_top_two_sources_with_dates():
    fake = _fake_web([("duckduckgo.com", _DDG),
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
    fake = _fake_web([("duckduckgo.com", _DDG),
                      ("a.example", _PAGE_A),
                      ("b.example", _PAGE_B)])
    result = search_web("bitcoin price", urlopen=fake)
    assert "Sources disagree" in result["detail"]
    assert "$44,700.10" in result["detail"]
    assert "$51,200.00" in result["detail"]


def test_research_loop_agreeing_sources_no_note():
    page_b_agree = _PAGE_B.replace("$51,200.00", "$44,710.00")
    fake = _fake_web([("duckduckgo.com", _DDG),
                      ("a.example", _PAGE_A),
                      ("b.example", page_b_agree)])
    result = search_web("bitcoin price", urlopen=fake)
    assert "Sources disagree" not in result["detail"]


def test_research_loop_blocked_source_snippet_fallback():
    fake = _fake_web([
        ("duckduckgo.com", _DDG),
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
    fake = _fake_web([("duckduckgo.com", _DDG)])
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


def test_knowledge_forces_search_and_language_instruction():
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
    assert searched, "knowledge must search first"
    assert result["route"] == "knowledge"
    assert result["source_url"] == "https://example.com/foto"
    prompt = fake.calls[0][-1]["content"]
    assert "same language as the question" in prompt
    assert "ONLY the search results" in prompt
