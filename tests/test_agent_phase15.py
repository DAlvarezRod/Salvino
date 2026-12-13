"""Agent Phase 1.5 tests — bare questions, exit aliases, maths,
misspellings, persona, memory, follow-ups."""
from agent import Agent
from camera import Camera


def make_agent(tmp_path, **kwargs):
    return Agent(camera=Camera(data_file=tmp_path / "captures.json"),
                 memory_path=tmp_path / "memory.json", **kwargs)


class WikiOK:
    """Fake provider that only knows photosynthesis (correct spelling)."""
    def __init__(self):
        self.seen = []

    def ask(self, question):
        self.seen.append(question)
        if "photosynthesis" in question.lower():
            return {"answer": "Photosynthesis is a system of biological processes.",
                    "detail": "Photosynthesis is a system of biological processes. "
                              "It converts light into energy.",
                    "source": "Wikipedia — Photosynthesis",
                    "source_url": "https://en.wikipedia.org/wiki/Photosynthesis",
                    "sources": [{"title": "Photosynthesis",
                                 "url": "https://en.wikipedia.org/wiki/Photosynthesis"}],
                    "provider": "wikipedia", "found": True, "error": ""}
        return {"answer": None, "detail": f"No Wikipedia page found for '{question}'.",
                "source": "Wikipedia", "source_url": "", "sources": [],
                "provider": "wikipedia", "found": False, "error": ""}


def test_bare_question_routes_to_ask(tmp_path):
    agent = make_agent(tmp_path, llm_provider=WikiOK())
    text, should_exit = agent.handle("what is photosynthesis")
    assert "Photosynthesis is a system" in text
    assert should_exit is False


def test_bare_question_with_question_mark(tmp_path):
    agent = make_agent(tmp_path, llm_provider=WikiOK())
    text, _ = agent.handle("what is photosynthesis?")
    assert "Photosynthesis is a system" in text


def test_bye_exits(tmp_path):
    _, should_exit = make_agent(tmp_path).handle("bye")
    assert should_exit is True


def test_close_exits(tmp_path):
    _, should_exit = make_agent(tmp_path).handle("close")
    assert should_exit is True


def test_goodbye_and_salir_exit(tmp_path):
    for word in ("goodbye", "salir", "quit"):
        _, should_exit = make_agent(tmp_path).handle(word)
        assert should_exit is True


def test_bare_math_routes_to_solver(tmp_path):
    text, _ = make_agent(tmp_path).handle("what is 2+2 * 3")
    assert "8" in text


def test_solve_command(tmp_path):
    text, _ = make_agent(tmp_path).handle("solve x^2 - 4 = 0")
    assert "x = -2" in text and "x = 2" in text


def test_misspelled_question_is_corrected(tmp_path):
    provider = WikiOK()
    agent = make_agent(tmp_path, llm_provider=provider)
    text, _ = agent.handle("what is fotosynthesis")
    assert "Photosynthesis is a system" in text
    # The provider must have received the corrected spelling.
    assert any("photosynthesis" in q.lower() for q in provider.seen)
    assert "fotosynthesis" in text.lower() or "Spelling" in text


def test_misspelled_command_photot_works(tmp_path):
    text, _ = make_agent(tmp_path).handle("photot")
    assert "IMG_" in text
    assert "Understood 'photo'" in text


def test_misspelled_command_lok_works(tmp_path):
    text, _ = make_agent(tmp_path).handle("lok a red bike")
    assert "red bike" in text


def test_remember_and_who_am_i(tmp_path):
    agent = make_agent(tmp_path)
    text, _ = agent.handle("remember that I like jazz")
    assert "Noted" in text
    text, _ = agent.handle("who am I?")
    assert "David" in text
    assert "jazz" in text


def test_personal_how_are_you(tmp_path):
    text, _ = make_agent(tmp_path).handle("how are you")
    assert "Running well" in text


def test_opinion_question_gets_verdict(tmp_path):
    text, _ = make_agent(tmp_path).handle(
        "what do you think about learning French")
    assert "view" in text.lower()
    assert "Tradeoff" in text


def test_followup_derivative_uses_last_expression(tmp_path):
    agent = make_agent(tmp_path)
    agent.handle("derivative of x^3")
    text, _ = agent.handle("and what about its derivative?")
    assert "3*x**2" in text


def test_ask_detail_has_answer_why_sources(tmp_path):
    agent = make_agent(tmp_path, llm_provider=WikiOK())
    text, _ = agent.handle("ask what is photosynthesis")
    assert "Answer:" in text
    assert "Why:" in text
    assert "Sources:" in text
    assert "en.wikipedia.org/wiki/Photosynthesis" in text
