"""Eval runner — Phase 8: 'smarter' becomes a number.

Runs the fixed 55-question set (``evals/questions.json``) through
Salvino's real brain pipeline and grades each answer with checks a
program can verify:

* route taken == expected route (routing is policy, not vibes)
* a source is cited when the question requires one
  (``source_url`` set, or a URL in the answer text)
* the answer contains at least one expected term
  (``contains_any``; empty list = no term check)
* no forbidden term appears (contamination / invented certainty)

Latency is measured per question. The score prints as X/55 with a
per-category breakdown, and a dated record is appended to
``evals/history.json`` so the score is tracked over time — every
future change (model, routing rule, memory) is measured against
the same exam, so regressions cannot hide.

Dates grade offline/deterministically (no model decides them).
Other categories use whatever live tiers are configured in the
environment (Gemini / Nemotron / Ollama); with no tier configured
they fail honestly with the reason recorded, never a fake pass.

Usage:
    python -m evals.run_evals [--category dates] [--limit 10]
                              [--no-history] [--delay 1.5]

Phase 8.2 pacing: questions that hit web search (current /
knowledge routes, incl. conversation turns) are spaced by
``--delay`` seconds (default 1.5) so the exam measures Salvino,
not the search provider's bot-check rate limit —
back-to-back searches dropped the Dec 15 re-run 45 to 43/50.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

QUESTIONS_PATH = Path(__file__).with_name("questions.json")
HISTORY_PATH = Path(__file__).with_name("history.json")


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return data["questions"]


def grade(question: dict, result: dict) -> dict:
    """Grade one brain result against one eval question.

    Pure function — no I/O, no model. Returns
    {"id", "category", "passed", "failures": [str]}.
    """
    checks = question.get("checks") or {}
    text = " ".join(str(result.get(k) or "")
                    for k in ("hud", "detail")).lower()
    failures = []
    if not result.get("found"):
        failures.append("no answer: "
                        + str(result.get("error")
                              or result.get("detail")
                              or "brain returned nothing"))
    route = result.get("route") or ""
    if route != question.get("expected_route"):
        failures.append(f"route {route!r} != expected "
                        f"{question.get('expected_route')!r}")
    if checks.get("requires_source"):
        cited = bool(result.get("source_url")) or "http" in text
        if not cited:
            failures.append("no source cited")
    contains = [t.lower() for t in checks.get("contains_any") or []]
    if contains and not any(t in text for t in contains):
        failures.append("answer contains none of "
                        + ", ".join(contains[:5]))
    for term in checks.get("forbidden") or []:
        if term.lower() in text:
            failures.append(f"forbidden term present: {term!r}")
    return {"id": question["id"], "category": question["category"],
            "passed": not failures, "failures": failures}


def _default_answer_fn():
    """The real pipeline: Agent's brain + executor + memory.

    One Agent for the whole run; conversation history is passed
    explicitly per question so multi-turn sequences keep context
    and single questions start clean.

    Phase 9: memory questions carry a ``setup`` field (seeded
    profile facts / episodes, optionally a forget) applied to
    the agent's real memory store before the question runs —
    the exam measures recall of a known past, and forget
    actually forgetting. Seeded rows stay in David's store
    afterwards (visible via `memory`, deletable via `forget`),
    like any episode.
    """
    from agent import Agent
    agent = Agent()

    def answer(text: str, history: list[dict]) -> dict:
        return agent.brain.reason(
            text, history=history,
            tools=agent._brain_executor(text),
            memory_facts=agent.memory.context_for(text))

    def setup(question: dict) -> None:
        spec = question.get("setup") or {}
        for fact in spec.get("profile") or []:
            agent.memory.set_profile(
                fact["key"], fact["value"],
                fact.get("text", ""))
        for episode in spec.get("episodes") or []:
            agent.memory.add_episode(
                episode["summary"],
                date=episode.get("date"))
        if spec.get("forget"):
            agent.memory.forget(spec["forget"])

    answer.setup = setup
    return answer


def _hits_search(question: dict) -> bool:
    """True when any turn routes to a searching route."""
    if question.get("expected_route") in ("current", "knowledge"):
        return True
    try:
        from routing import route_question
        turns = question.get("turns") or [question["question"]]
        return any(route_question(t)["route"]
                   in ("current", "knowledge") for t in turns)
    except Exception:
        return False


def run_evals(questions: list[dict], answer_fn=None,
              delay: float = 1.5, sleep=time.sleep) -> dict:
    """Run *questions*, return the scored report dict.

    ``delay`` paces search-hitting questions (Phase 8.2): sleep
    that long before each searching question after the first.
    Tests pass delay=0 (or a fake sleep) — no real waiting.
    """
    answer = answer_fn or _default_answer_fn()
    rows = []
    searched = False
    for question in questions:
        if delay and _hits_search(question):
            if searched:
                sleep(delay)
            searched = True
        # Phase 9 memory seeding (no-op for other categories /
        # injected fakes without a setup hook).
        setup_hook = getattr(answer, "setup", None)
        if callable(setup_hook) and question.get("setup"):
            try:
                setup_hook(question)
            except Exception:
                pass  # grading will show the failure honestly
        turns = question.get("turns") or [question["question"]]
        history: list[dict] = []
        result: dict = {}
        started = time.perf_counter()
        try:
            for turn in turns:
                result = answer(turn, history)
                history.append({"role": "user", "content": turn})
                history.append({
                    "role": "assistant",
                    "content": str(result.get("detail")
                                   or result.get("hud") or "")})
        except Exception as exc:  # a crash is a failed eval
            result = {"found": False, "route": "",
                      "error": f"{type(exc).__name__}: {exc}"}
        latency = time.perf_counter() - started
        row = grade(question, result)
        row["latency_s"] = round(latency, 3)
        row["provider"] = result.get("provider") or ""
        row["route"] = result.get("route") or ""
        rows.append(row)
    by_category: dict[str, dict] = {}
    for row in rows:
        cat = by_category.setdefault(
            row["category"], {"passed": 0, "total": 0})
        cat["total"] += 1
        cat["passed"] += int(row["passed"])
    return {
        "date": datetime.now(timezone.utc).isoformat(),
        "score": sum(int(r["passed"]) for r in rows),
        "total": len(rows),
        "by_category": by_category,
        "results": rows,
    }


def append_history(report: dict,
                   path: Path = HISTORY_PATH) -> None:
    """Append a dated score record to history.json (a JSON list)."""
    path = Path(path)
    history = []
    if path.exists():
        try:
            history = json.loads(path.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            history = []
    if not isinstance(history, list):
        history = []
    history.append({
        "date": report["date"],
        "score": report["score"],
        "total": report["total"],
        "by_category": report["by_category"],
        "failed": [r["id"] for r in report["results"]
                   if not r["passed"]],
    })
    path.write_text(json.dumps(history, indent=2,
                               ensure_ascii=False),
                    encoding="utf-8")


def format_report(report: dict) -> str:
    lines = [f"Salvino evals — {report['date'][:10]}",
             f"Score: {report['score']}/{report['total']}"]
    for cat, counts in report["by_category"].items():
        lines.append(f"  {cat:<14} {counts['passed']}/"
                     f"{counts['total']}")
    failed = [r for r in report["results"] if not r["passed"]]
    if failed:
        lines.append("Failed:")
        for row in failed:
            lines.append(f"  {row['id']}: "
                         + "; ".join(row["failures"]))
    slowest = sorted(report["results"],
                     key=lambda r: -r["latency_s"])[:3]
    if slowest:
        lines.append("Slowest: " + ", ".join(
            f"{r['id']} {r['latency_s']}s" for r in slowest))
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Salvino's 55-question eval set.")
    parser.add_argument("--category",
                        help="only this category "
                             "(dates/current/knowledge/personal/"
                             "conversation/hard)")
    parser.add_argument("--limit", type=int,
                        help="only the first N questions")
    parser.add_argument("--no-history", action="store_true",
                        help="do not append to evals/history.json")
    parser.add_argument("--delay", type=float, default=1.5,
                        help="seconds between search-hitting "
                             "questions (default 1.5; 0 = none)")
    args = parser.parse_args(argv)
    questions = load_questions()
    if args.category:
        questions = [q for q in questions
                     if q["category"] == args.category]
    if args.limit:
        questions = questions[:args.limit]
    report = run_evals(questions, delay=args.delay)
    print(format_report(report))
    if not args.no_history:
        append_history(report)
        print(f"Recorded in {HISTORY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
