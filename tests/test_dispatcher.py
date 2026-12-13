"""Dispatcher tests — wake word, exact, prefix, fuzzy, unknown."""
from dispatcher import parse_command, parse_translate_args, strip_wake_word


def test_strip_wake_word_with_comma():
    assert strip_wake_word("hey Salvino, take a photo") == "take a photo"


def test_strip_wake_word_without_wake_word_unchanged():
    assert strip_wake_word("photo") == "photo"


def test_exact_command_photo():
    assert parse_command("photo").name == "photo"


def test_exact_command_with_wake_word():
    assert parse_command("hey Salvino photo").name == "photo"


def test_prefix_command_look_keeps_args():
    parsed = parse_command("look a red bike by a door")
    assert parsed.name == "look"
    assert parsed.args == "a red bike by a door"


def test_prefix_command_ask_keeps_args():
    parsed = parse_command("ask what time is it")
    assert parsed.name == "ask"
    assert parsed.args == "what time is it"


def test_fuzzy_suggests_close_command():
    parsed = parse_command("phto")
    assert parsed.name == "unknown"
    assert parsed.suggestion == "photo"


def test_unknown_with_no_close_match_has_no_suggestion():
    parsed = parse_command("blorp")
    assert parsed.name == "unknown"
    assert parsed.suggestion == ""


def test_parse_translate_args_ok():
    assert parse_translate_args("hola to english") == ("hola", "english")


def test_parse_translate_args_missing_to_returns_none():
    assert parse_translate_args("hola english") is None
    assert parse_translate_args("to english") is None
