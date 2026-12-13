"""Salvino Phase 4 tests — bilingual greetings, Spanish date/time,
safe exit.

David's exact failing inputs, tested locally Nov 16, 2026:
  "hola Salvino"      -> was HELP (misread as 'help')
  "hi Salvino"        -> was HMM "Did you mean 'greeting'?" (no handler)
  "que dia es hoy?"   -> was GOODBYE (misread as 'quit' and exited)
All three must now work, and no question may ever shut Salvino down.
"""

import shutil
from pathlib import Path

import pytest

from agent import Agent
from camera import Camera
from dispatcher import KNOWN_COMMANDS, parse_command
from language import detect_language, is_exit_text
from reasoning import IntentClassifier
from spell import correct_command, correct_text

INTENTS_FILE = Path(__file__).parent.parent / "data" / "intents.json"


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


# -- Bug 1: Spanish greeting ---------------------------------------------------

@pytest.mark.parametrize("text", [
    "hola Salvino", "hola", "buenos dias", "buenos días",
    "buenas tardes", "buenas noches", "que tal", "qué tal",
])
def test_spanish_greetings_greet_in_spanish(tmp_path, text):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle(text)
    assert should_exit is False
    assert "GREETING" in out.upper()
    assert "Hola" in out
    assert "HELP" not in out.upper().split("DETAIL")[0]


@pytest.mark.parametrize("text", [
    "hi Salvino", "hey Salvino", "hello", "hi", "good morning",
])
def test_english_greetings_greet(tmp_path, text):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle(text)
    assert should_exit is False
    assert "GREETING" in out.upper()
    assert "HMM" not in out.upper()
    assert "Did you mean" not in out


def test_wake_word_alone_greets_not_help(tmp_path):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle("hey Salvino")
    assert should_exit is False
    assert "GREETING" in out.upper()
    assert "help | look" not in out


def test_greeting_is_not_logged_as_miss(tmp_path):
    agent = make_agent(tmp_path)
    agent.handle("hi Salvino")
    agent.handle("hola Salvino")
    assert agent.missed.count() == 0


# -- Bug 2 (classifier side): greetings / date-time classify right -----------

@pytest.mark.parametrize("text,want", [
    ("hola Salvino", "greeting"),
    ("buenos dias", "greeting"),
    ("hi Salvino", "greeting"),
    ("que dia es hoy?", "date_time"),
    ("qué día es hoy", "date_time"),
    ("que fecha es hoy?", "date_time"),
    ("que hora es?", "time"),
    ("qué hora es", "time"),
    ("what day is it today?", "date_time"),
    ("what time is it", "time"),
])
def test_phase4_intents_classify(tmp_path, text, want):
    clf = make_classifier(tmp_path)
    r = clf.classify(text)
    assert r["intent"] == want, (text, r)


def test_language_detection(tmp_path):
    assert detect_language("que dia es hoy?") == "es"
    assert detect_language("hola Salvino") == "es"
    assert detect_language("what time is it") == "en"
    assert detect_language("hi Salvino") == "en"


# -- Bug 3: Spanish date/time answers, never exits ----------------------------

def test_que_dia_es_hoy_answers_real_spanish_date(tmp_path):
    from language import WEEKDAYS_ES, MONTHS_ES, now_bogota
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle("que dia es hoy?")
    assert should_exit is False
    assert "GOODBYE" not in out.upper()
    now = now_bogota()
    assert WEEKDAYS_ES[now.weekday()] in out
    assert MONTHS_ES[now.month - 1] in out
    assert str(now.day) in out
    assert str(now.year) in out


def test_que_fecha_es_hoy(tmp_path):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle("que fecha es hoy?")
    assert should_exit is False
    assert "Hoy es" in out


def test_que_hora_es_answers_time(tmp_path):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle("que hora es?")
    assert should_exit is False
    assert ":" in out
    assert "Son las" in out or "Es la" in out


def test_what_day_is_it_today_english(tmp_path):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle("what day is it today?")
    assert should_exit is False
    assert "Today is" in out


def test_what_time_is_it_english(tmp_path):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle("what time is it?")
    assert should_exit is False
    assert ":" in out
    assert "It's" in out


def test_ask_what_time_is_it_still_asks_wikipedia(tmp_path):
    # "ask what time is it" is a command, not a date/time question —
    # it must keep its ask behaviour, not be hijacked. Fake provider
    # so the test never touches the network.
    class WikiNo:
        name = "wikipedia"

        def ask(self, question, history=None):
            return {"answer": None,
                    "detail": f"No Wikipedia page found for '{question}'.",
                    "source": "Wikipedia", "source_url": "", "sources": [],
                    "provider": "wikipedia", "found": False, "error": ""}

    agent = make_agent(tmp_path, llm_provider=WikiNo())
    out, should_exit = agent.handle("ask what time is it")
    assert should_exit is False
    assert "ASK" in out
    assert "I don't know that yet" in out


# -- Bug 3: exit is exact-only -------------------------------------------------

@pytest.mark.parametrize("text", [
    "que", "dia", "hoy", "hola", "help", "que dia es hoy?",
    "que es la fotosintesis", "que hora es?",
])
def test_spanish_words_never_exit(tmp_path, text):
    agent = make_agent(tmp_path)
    _, should_exit = agent.handle(text)
    assert should_exit is False, text


@pytest.mark.parametrize("text", [
    "bye", "goodbye", "quit", "exit", "close", "salir",
    "adios", "adiós", "chau", "hasta luego",
    "bye!", "hey Salvino, bye", "bye Salvino",
])
def test_explicit_exits_still_exit(tmp_path, text):
    agent = make_agent(tmp_path)
    out, should_exit = agent.handle(text)
    assert should_exit is True, text
    assert "GOODBYE" in out.upper()


def test_is_exit_text_unit():
    assert is_exit_text("bye") is True
    assert is_exit_text("bye!") is True
    assert is_exit_text("hasta luego") is True
    assert is_exit_text("que") is False
    assert is_exit_text("que dia es hoy?") is False
    assert is_exit_text("hola") is False
    assert is_exit_text("help") is False
    assert is_exit_text("dia") is False


def test_dispatcher_never_suggests_quit_for_spanish(tmp_path):
    assert parse_command("que dia es hoy?").suggestion == ""
    assert parse_command("hola Salvino").suggestion == ""
    assert parse_command("que").suggestion == ""
    # Single-word typo correction still works for real commands.
    assert parse_command("phto").suggestion == "photo"


def test_spell_never_corrects_spanish_to_commands():
    assert correct_command("hola", KNOWN_COMMANDS) is None
    assert correct_command("que", KNOWN_COMMANDS) is None
    assert correct_command("hola", KNOWN_COMMANDS) != "help"
    assert correct_command("que", KNOWN_COMMANDS) != "quit"
    # Real typos still correct.
    assert correct_command("photot", KNOWN_COMMANDS) == "photo"


def test_spell_leaves_spanish_sentences_alone():
    corrected, changes = correct_text("hola Salvino")
    assert corrected == "hola Salvino"
    assert changes == []
    corrected, changes = correct_text("que dia es hoy?")
    assert corrected == "que dia es hoy?"
    assert changes == []
