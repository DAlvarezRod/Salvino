"""Spelling tolerance tests — Phase 1.5."""
from spell import correct_command, correct_text, correct_word, levenshtein

COMMANDS = ["help", "look", "photo", "record", "ask", "translate",
            "time", "battery", "clear", "exit", "listen", "remember"]


def test_levenshtein_basics():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("photo", "photo") == 0
    assert levenshtein("photot", "photo") == 1


def test_correct_word_fotosynthesis():
    assert correct_word("fotosynthesis") == "photosynthesis"


def test_correct_text_question():
    corrected, changes = correct_text("what is fotosynthesis")
    assert corrected == "what is photosynthesis"
    assert ("fotosynthesis", "photosynthesis") in changes


def test_correct_text_leaves_known_words_alone():
    corrected, changes = correct_text("what is photosynthesis")
    assert corrected == "what is photosynthesis"
    assert changes == []


def test_correct_text_keeps_proper_nouns():
    corrected, _ = correct_text("who is David")
    assert "David" in corrected


def test_correct_command_photot():
    assert correct_command("photot", COMMANDS) == "photo"


def test_correct_command_lok():
    assert correct_command("lok", COMMANDS) == "look"


def test_correct_command_trnaslate():
    assert correct_command("trnaslate", COMMANDS) == "translate"


def test_correct_command_unknown_stays_none():
    assert correct_command("blorp", COMMANDS) is None


def test_correct_command_exact_returns_none():
    assert correct_command("photo", COMMANDS) is None
